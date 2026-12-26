// src/models/qwen4exp/kernels/qsa_dec_q8.cu - exact two-pass INT8-g32 decode QSA block selection.
// Built WITHOUT --use_fast_math so IEEE-754 directed rounding (__fsub_rd, __fadd_ru, __fmaf_ru, __dadd_ru,
// __dmul_ru, __dsub_ru, __dsub_rd, __dsqrt_ru, __double2float_ru) produces rigorous score intervals enclosing
// block_scores_kernel bit for bit.
#include "basalt/models/qwen4exp/kernels/qsa_dec_q8.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "qsa_dec_q8_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>

namespace basalt::kernels {
namespace {

// ============================= Quantize kernels =============================

__global__ void __launch_bounds__(256) qsa_idx_q8_quantize_kernel(const float* __restrict__ pooled,
                                                                  int64_t pooled_stride, uint8_t* __restrict__ q8,
                                                                  int64_t q8_stride, int64_t b0, int64_t b1) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t b = b0 + (int64_t) blockIdx.x * 8 + warp;
    if (b >= b1) return;

    const float4 v = reinterpret_cast<const float4*>(pooled + b * pooled_stride)[lane];
    const bool fin = isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w);
    const bool all_fin = __all_sync(0xffffffffu, fin);

    // Group-of-32 (8 consecutive lanes) abs-max
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const __half sh = __float2half_rn((all_fin && am > 0.0f) ? (am / 127.0f) : 0.0f);
    const float sc = __half2float(sh);
    const bool sc_ok = all_fin && isfinite(sc);
    const float inv = (sc_ok && sc > 0.0f) ? (1.0f / sc) : 0.0f;

    auto qclamp = [&](float x) -> int {
        if (!sc_ok || sc <= 0.0f) return 0;
        int q = __float2int_rn(x * inv);
        return q < -127 ? -127 : (q > 127 ? 127 : q);
    };
    const int q0 = qclamp(v.x), q1 = qclamp(v.y), q2 = qclamp(v.z), q3 = qclamp(v.w);
    const int32_t packed = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
    uint8_t* dst = q8 + b * q8_stride;
    reinterpret_cast<int32_t*>(dst)[lane] = packed;

    double r2 = 0.0, k2 = 0.0;
    const double sc_d = sc_ok ? (double) sc : 0.0;
    auto acc_elem = [&](float orig, int qv) {
        const double kh = (double) qv * sc_d;
        const double e_hi = fmax(fabs(__dsub_ru((double) orig, kh)), fabs(__dsub_rd((double) orig, kh)));
        r2 = __dadd_ru(r2, __dmul_ru(e_hi, e_hi));
        k2 = __dadd_ru(k2, __dmul_ru(kh, kh));
    };
    acc_elem(v.x, q0);
    acc_elem(v.y, q1);
    acc_elem(v.z, q2);
    acc_elem(v.w, q3);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        r2 = __dadd_ru(r2, __shfl_xor_sync(0xffffffffu, r2, o));
        k2 = __dadd_ru(k2, __shfl_xor_sync(0xffffffffu, k2, o));
    }
    const bool all_sc_ok = __all_sync(0xffffffffu, sc_ok);
    const uint16_t sbits = sc_ok ? __half_as_ushort(sh) : (uint16_t) 0;
    const uint32_t s0 = (uint32_t) __shfl_sync(0xffffffffu, sbits, 0);
    const uint32_t s1 = (uint32_t) __shfl_sync(0xffffffffu, sbits, 8);
    const uint32_t s2 = (uint32_t) __shfl_sync(0xffffffffu, sbits, 16);
    const uint32_t s3 = (uint32_t) __shfl_sync(0xffffffffu, sbits, 24);
    if (lane == 0) {
        float rn = __double2float_ru(__dsqrt_ru(r2));
        float kn = __double2float_ru(__dsqrt_ru(k2));
        if (!all_sc_ok || !(rn <= FLT_MAX)) rn = __int_as_float(0x7f800000);
        if (!all_sc_ok || !(kn <= FLT_MAX)) kn = __int_as_float(0x7f800000);
        uint4 meta;
        meta.x = s0 | (s1 << 16);
        meta.y = s2 | (s3 << 16);
        meta.z = __float_as_uint(rn);
        meta.w = __float_as_uint(kn);
        *reinterpret_cast<uint4*>(dst + 128) = meta;
    }
}

__global__ void __launch_bounds__(32) qsa_idx_q8_set_synced_kernel(int32_t* synced_dev, int32_t val) {
    if (threadIdx.x == 0) *synced_dev = val;
}

// ============================= Kernel 1: Sample Floor =============================

__device__ void sample_query_cta(int qi, const uint8_t* q8, int64_t q8_stride, const int32_t* synced_dev,
                                 const float* q_idx, const int32_t* steps, int64_t max_blocks, void* scratch) {
    __shared__ uint32_t s_samp[kQsaDecQ8SampleM];
    __shared__ float s_qn[4];
    __shared__ int hist[256];
    __shared__ int s_misc[2];
    __shared__ int s_bad;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    QueryMeta* meta = query_meta(scratch, qi);
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int pos = st[kStepPos], n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];

    if (n_kv <= width) {
        if (t == 0) { meta->mode = -1; meta->q8_safe = 0; meta->cand_cnt = 0; meta->cnt_cells_ge_F = 0; meta->bad = 0; }
        return;
    }
    const int synced = synced_dev != nullptr ? *synced_dev : 0;
    const int committed = pos > 0 ? (pos / R) : 0;
    int q8_safe = synced < committed ? synced : committed;
    if (q8_safe > n_bid) q8_safe = n_bid;
    if (q8_safe > (int) (max_blocks - 1)) q8_safe = (int) (max_blocks - 1);
    if (q8 == nullptr || q8_safe < kQsaDecQ8MinActiveBlocks) {
        if (t == 0) { meta->mode = 0; meta->q8_safe = 0; meta->cand_cnt = 0; meta->cnt_cells_ge_F = 0; meta->bad = 0; }
        return;
    }

    // Per-head upper-bound L2 norms Q_h in double (warps 0..3 -> heads 0..3).
    if (t == 0) s_bad = 0;
    __syncthreads();
    if (warp < IDX_HEADS) {
        const float4 qv = *reinterpret_cast<const float4*>(q_idx + ((size_t) qi * IDX_HEADS + warp) * IDX_DIM + lane * 4);
        const bool fin = isfinite(qv.x) && isfinite(qv.y) && isfinite(qv.z) && isfinite(qv.w);
        if (!__all_sync(0xffffffffu, fin)) {
            if (lane == 0) atomicExch(&s_bad, 1);
        } else {
            double s2 = 0.0;
            s2 = __dadd_ru(s2, __dmul_ru((double) qv.x, (double) qv.x));
            s2 = __dadd_ru(s2, __dmul_ru((double) qv.y, (double) qv.y));
            s2 = __dadd_ru(s2, __dmul_ru((double) qv.z, (double) qv.z));
            s2 = __dadd_ru(s2, __dmul_ru((double) qv.w, (double) qv.w));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s2 = __dadd_ru(s2, __shfl_xor_sync(0xffffffffu, s2, o));
            if (lane == 0) {
                const float qn = __double2float_ru(__dsqrt_ru(s2));
                if (!(qn <= FLT_MAX)) atomicExch(&s_bad, 1);
                s_qn[warp] = qn;
            }
        }
    }
    __syncthreads();
    if (s_bad) {
        if (t == 0) { meta->mode = 0; meta->q8_safe = 0; meta->cand_cnt = 0; meta->cnt_cells_ge_F = 0; meta->bad = 1; }
        return;
    }

    const float* qb = q_idx + (size_t) qi * IDX_HEADS * IDX_DIM + lane * 4;
    const float4 q0 = *reinterpret_cast<const float4*>(qb);
    const float4 q1 = *reinterpret_cast<const float4*>(qb + IDX_DIM);
    const float4 q2 = *reinterpret_cast<const float4*>(qb + 2 * IDX_DIM);
    const float4 q3 = *reinterpret_cast<const float4*>(qb + 3 * IDX_DIM);

    const int stride = q8_safe / kQsaDecQ8SampleM > 0 ? q8_safe / kQsaDecQ8SampleM : 1;
    int m_n = (q8_safe + stride - 1) / stride;
    if (m_n > kQsaDecQ8SampleM) m_n = kQsaDecQ8SampleM;

    for (int i = warp; i < m_n; i += (kRefThreads >> 5)) {
        const int64_t b = (int64_t) i * stride;
        float Lb, Ub;
        bool ok;
        q8_block_bounds_1q(q8 + b * q8_stride, q0, q1, q2, q3, s_qn, lane, Lb, Ub, ok);
        if (lane == 0) {
            s_samp[i] = ok ? order_key(Lb) : 0u;
            if (!ok) atomicExch(&s_bad, 1);
        }
    }
    __syncthreads();
    if (s_bad) {
        if (t == 0) { meta->mode = 0; meta->q8_safe = 0; meta->cand_cnt = 0; meta->cnt_cells_ge_F = 0; meta->bad = 1; }
        return;
    }

    // 4.5-sigma binomial margin so P(cnt_cells_ge_F < width) < 1e-5 even at 512K-1M contexts.
    const int w_tail = n_kv - n_bid * R;
    const int k_blk = w_tail > 0 ? ((width - w_tail + R - 1) / R + 1) : ((width + R - 1) / R);
    const float expected = ((float) k_blk * (float) m_n) / (float) q8_safe;
    int ks = (int) ceilf(1.35f * expected + 4.5f * sqrtf(expected) + 4.0f);
    if (ks < 1) ks = 1;
    if (ks > m_n) ks = m_n;

    const uint32_t thr_k = cta_radix_select(s_samp, nullptr, nullptr, m_n, ks, true, 0, 0, hist, s_misc);
    if (t == 0) {
        meta->qn[0] = s_qn[0]; meta->qn[1] = s_qn[1]; meta->qn[2] = s_qn[2]; meta->qn[3] = s_qn[3];
        meta->F = key_to_float(thr_k);
        meta->q8_safe = q8_safe;
        meta->mode = 1;
        meta->cnt_cells_ge_F = 0;
        meta->cand_cnt = 0;
        meta->bad = 0;
    }
}

__global__ void __launch_bounds__(kRefThreads, 2) q8_sample_solo_kernel(const uint8_t* q8, int64_t q8_stride,
                                                                        const int32_t* synced_dev, const float* q_idx,
                                                                        const int32_t* steps, int nq, int64_t max_blocks,
                                                                        void* scratch) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi < nq) sample_query_cta(qi, q8, q8_stride, synced_dev, q_idx, steps, max_blocks, scratch);
}

__global__ void __launch_bounds__(kRefThreads, 2) q8_sample_seg_kernel(QsaSegTable tab, const float* q_idx,
                                                                       const int32_t* steps, int nq, int64_t max_blocks,
                                                                       void* scratch) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi < nq) {
        const int slot = tab.rows[qi].slot;
        if (slot < 0) {
            if (threadIdx.x == 0) {
                QueryMeta* m = query_meta(scratch, qi);
                m->mode = -1; m->q8_safe = 0; m->cand_cnt = 0; m->cnt_cells_ge_F = 0; m->bad = 0;
            }
        } else {
            const QsaSegSlot& sl = tab.slots[slot];
            sample_query_cta(qi, sl.idx_q8, (int64_t) sl.idx_q8_stride, sl.idx_q8_synced, q_idx, steps, max_blocks, scratch);
        }
    }
}

// ============================= Kernel 2: Quantized Scan =============================

template <int NQ>
__device__ __forceinline__ void scan_group_run(const float* pooled, int64_t ps, const uint8_t* q8, int64_t q8_stride,
                                               const float* dead, const float* q_idx, const int32_t* steps, int rq0,
                                               int rlen, int64_t max_blocks, float* scores, void* scratch,
                                               int local_bx, int local_gx) {
    constexpr int V = NQ * IDX_HEADS;
    constexpr int STEP = 32 / V;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    bool any_q8 = false, any_fp32 = false;
    int64_t q8_lo = INT64_MAX, top_all = -1;
    for (int qi = 0; qi < rlen; ++qi) {
        const int qc = rq0 + qi;
        const QueryMeta* m = query_meta(scratch, qc);
        const int md = m->mode;
        if (md == 1) {
            any_q8 = true;
            if (m->q8_safe < q8_lo) q8_lo = m->q8_safe;
        } else if (md == 0) {
            any_fp32 = true;
        }
        if (md >= 0) {
            const int nb = steps[(size_t) qc * kStepCount + kStepNBid];
            if (nb > top_all) top_all = nb;
        }
    }
    if (!any_q8 && !any_fp32) return;

    float4 qr[NQ][IDX_HEADS];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        const int qc = rq0 + (qi < rlen ? qi : rlen - 1);
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            qr[qi][h] = *reinterpret_cast<const float4*>(q_idx + ((size_t) qc * IDX_HEADS + h) * IDX_DIM + lane * 4);
    }

    const int mine = lane / (4 * STEP);
    const int hd = (lane / STEP) & 3;
    const bool active_mine = mine < rlen;
    const bool writer = (lane % (4 * STEP) == 0) && active_mine;
    const QueryMeta* my_m_ro = active_mine ? query_meta(scratch, rq0 + mine) : nullptr;
    const int my_mode = active_mine ? my_m_ro->mode : -1;
    const int32_t* my_st = active_mine ? (steps + (size_t) (rq0 + mine) * kStepCount) : nullptr;
    const int my_nbid = active_mine ? my_st[kStepNBid] : -1;
    const int my_w_tail = active_mine ? (my_st[kStepNKv] - my_nbid * R) : 0;
    const float my_F = (my_mode == 1) ? my_m_ro->F : 0.0f;
    const float my_qnh = (my_mode == 1) ? my_m_ro->qn[hd] : 0.0f;
    QueryMeta* my_meta = writer ? query_meta(scratch, rq0 + mine) : nullptr;
    int32_t* my_cblk = writer ? query_cand_blk(scratch, rq0 + mine) : nullptr;
    float* my_cL = writer ? query_cand_L(scratch, rq0 + mine) : nullptr;
    float* my_cU = writer ? query_cand_U(scratch, rq0 + mine) : nullptr;

    const int64_t lim = top_all < max_blocks - 1 ? top_all : max_blocks - 1;
    const int64_t wstride = (int64_t) local_gx * kScanWarps;
    int64_t b = (int64_t) local_bx * kScanWarps + warp;

    // Fast path: all active queries use INT8-g32 two-pass with register double-buffering across blocks.
    if (any_q8 && !any_fp32) {
        int local_ge_F = 0;
        const int64_t q8_lim = q8_lo < (lim + 1) ? q8_lo : (lim + 1);
        if (b < q8_lim) {
            int32_t nxt_c4;
            uint4 nxt_meta;
            fetch_q8_raw(q8 + b * q8_stride, lane, nxt_c4, nxt_meta);
            for (; b < q8_lim; b += wstride) {
                const int32_t cur_c4 = nxt_c4;
                const uint4 cur_meta = nxt_meta;
                if (b + wstride < q8_lim) fetch_q8_raw(q8 + (b + wstride) * q8_stride, lane, nxt_c4, nxt_meta);
                float4 k4;
                float rnorm, knorm;
                unpack_q8_block(cur_c4, cur_meta, lane, k4, rnorm, knorm);
                const bool norm_ok = (rnorm <= FLT_MAX) && (knorm <= FLT_MAX) && (rnorm >= 0.0f) && (knorm >= 0.0f);
                float x[V];
#pragma unroll
                for (int qi = 0; qi < NQ; ++qi) {
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float4 q4 = qr[qi][h];
                        x[qi * IDX_HEADS + h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                    }
                }
                XorTreeQ8<V, 16>::run(x, lane);
                const float dot = x[0];
                const float rn_eff = __fmaf_ru(kAccFactor, knorm, rnorm);
                const float eps_h = __fmaf_ru(rn_eff, my_qnh, kAbsSlack);
                const int h_ok = (norm_ok && (fabsf(dot) <= FLT_MAX) && (eps_h <= FLT_MAX)) ? 1 : 0;
                const float lh = h_ok ? fmaxf(0.0f, __fsub_rd(dot, eps_h)) : 0.0f;
                const float uh = h_ok ? fmaxf(0.0f, __fadd_ru(dot, eps_h)) : 0.0f;
                const float l1 = __shfl_down_sync(0xffffffffu, lh, STEP);
                const float l2 = __shfl_down_sync(0xffffffffu, lh, 2 * STEP);
                const float l3 = __shfl_down_sync(0xffffffffu, lh, 3 * STEP);
                const float u1 = __shfl_down_sync(0xffffffffu, uh, STEP);
                const float u2 = __shfl_down_sync(0xffffffffu, uh, 2 * STEP);
                const float u3 = __shfl_down_sync(0xffffffffu, uh, 3 * STEP);
                const int ok1 = __shfl_down_sync(0xffffffffu, h_ok, STEP);
                const int ok2 = __shfl_down_sync(0xffffffffu, h_ok, 2 * STEP);
                const int ok3 = __shfl_down_sync(0xffffffffu, h_ok, 3 * STEP);
                if (writer && my_mode == 1) {
                    const float Lb = __fmul_rd(__fadd_rd(__fadd_rd(__fadd_rd(lh, l1), l2), l3), kSumDown);
                    const float Ub = __fmul_ru(__fadd_ru(__fadd_ru(__fadd_ru(uh, u1), u2), u3), kSumUp);
                    if (!(h_ok & ok1 & ok2 & ok3) || !(Lb <= FLT_MAX) || !(Ub <= FLT_MAX)) {
                        atomicExch(&my_meta->bad, 1);
                    } else {
                        if (Lb >= my_F) local_ge_F += R;
                        if (Ub >= my_F) {
                            const int idx = atomicAdd(&my_meta->cand_cnt, 1);
                            if (idx < kQsaDecQ8CandCap) {
                                my_cblk[idx] = (int32_t) b;
                                my_cL[idx] = Lb;
                                my_cU[idx] = Ub;
                            }
                        }
                    }
                }
            }
        }
        // Un-synced / speculative tail blocks [q8_lim, lim] scored directly in exact FP32.
        for (; b <= lim; b += wstride) {
            const float4 key = (b < top_all) ? *reinterpret_cast<const float4*>(pooled + b * ps + lane * 4)
                                             : *reinterpret_cast<const float4*>(dead + lane * 4);
            float x[V];
#pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                float4 k4 = key;
                if (qi < rlen && b == steps[(size_t) (rq0 + qi) * kStepCount + kStepNBid])
                    k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float4 q4 = qr[qi][h];
                    x[qi * IDX_HEADS + h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                }
            }
            XorTreeQ8<V, 16>::run(x, lane);
            const float r = x[0] > 0.0f ? x[0] : 0.0f;
            const float g1 = __shfl_down_sync(0xffffffffu, r, STEP);
            const float g2 = __shfl_down_sync(0xffffffffu, r, 2 * STEP);
            const float g3 = __shfl_down_sync(0xffffffffu, r, 3 * STEP);
            float sc = ((r + g1) + g2) + g3;
            if (writer && my_mode == 1 && b <= my_nbid) {
                const int w = (b < my_nbid) ? R : my_w_tail;
                if (w > 0) {
                    if (b == my_nbid) sc += 1e9f;
                    if (!isfinite(sc)) {
                        atomicExch(&my_meta->bad, 1);
                    } else if (sc >= my_F) {
                        local_ge_F += w;
                        const int idx = atomicAdd(&my_meta->cand_cnt, 1);
                        if (idx < kQsaDecQ8CandCap) {
                            my_cblk[idx] = (int32_t) b;
                            my_cL[idx] = sc;
                            my_cU[idx] = sc;
                        }
                    }
                }
            }
        }
        if (writer && my_mode == 1 && local_ge_F > 0) atomicAdd(&my_meta->cnt_cells_ge_F, local_ge_F);
        return;
    }

    // Short-context or mixed FP32 path (exact block_scores_rg / block_scores_seg arithmetic).
    int local_ge_F = 0;
    for (; b <= lim; b += wstride) {
        const float4 key = (b < top_all) ? *reinterpret_cast<const float4*>(pooled + b * ps + lane * 4)
                                         : *reinterpret_cast<const float4*>(dead + lane * 4);
        float x[V];
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            float4 k4 = key;
            if (qi < rlen && b == steps[(size_t) (rq0 + qi) * kStepCount + kStepNBid])
                k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[qi][h];
                x[qi * IDX_HEADS + h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
        }
        XorTreeQ8<V, 16>::run(x, lane);
        const float r = x[0] > 0.0f ? x[0] : 0.0f;
        const float g1 = __shfl_down_sync(0xffffffffu, r, STEP);
        const float g2 = __shfl_down_sync(0xffffffffu, r, 2 * STEP);
        const float g3 = __shfl_down_sync(0xffffffffu, r, 3 * STEP);
        float sc = ((r + g1) + g2) + g3;
        if (writer && b <= my_nbid) {
            if (b == my_nbid && my_w_tail != 0) sc += 1e9f;
            if (my_mode == 0) {
                scores[(size_t) (rq0 + mine) * max_blocks + b] = sc;
            } else if (my_mode == 1) {
                const int w = (b < my_nbid) ? R : my_w_tail;
                if (w > 0) {
                    if (!isfinite(sc)) {
                        atomicExch(&my_meta->bad, 1);
                    } else if (sc >= my_F) {
                        local_ge_F += w;
                        const int idx = atomicAdd(&my_meta->cand_cnt, 1);
                        if (idx < kQsaDecQ8CandCap) {
                            my_cblk[idx] = (int32_t) b;
                            my_cL[idx] = sc;
                            my_cU[idx] = sc;
                        }
                    }
                }
            }
        }
    }
    if (writer && my_mode == 1 && local_ge_F > 0) atomicAdd(&my_meta->cnt_cells_ge_F, local_ge_F);
}

template <int NQ>
__global__ void __launch_bounds__(kScanWarps * 32, 2) q8_scan_solo_kernel(const float* pooled, int64_t ps,
                                                                          const uint8_t* q8, int64_t q8_stride,
                                                                          const float* dead, const float* q_idx,
                                                                          const int32_t* steps, int nq,
                                                                          int64_t max_blocks, float* scores,
                                                                          void* scratch) {
    pdl_wait();
    pdl_launch_dependents();
    const int rq0 = (int) blockIdx.y * NQ;
    if (rq0 < nq) {
        const int rlen = (nq - rq0 < NQ) ? (nq - rq0) : NQ;
        scan_group_run<NQ>(pooled, ps, q8, q8_stride, dead, q_idx, steps, rq0, rlen, max_blocks, scores, scratch,
                           (int) blockIdx.x, (int) gridDim.x);
    }
}

__global__ void __launch_bounds__(kScanWarps * 32, 2) q8_scan_seg_kernel(QsaSegTable tab, const float* q_idx,
                                                                         const int32_t* steps, int nq,
                                                                         int64_t max_blocks, float* scores,
                                                                         void* scratch) {
    pdl_wait();
    pdl_launch_dependents();
    if (nq <= 0 || max_blocks <= 0) return;
    __shared__ int32_t s_row_slot[kSegPlanMaxQ8];
    __shared__ int32_t s_row_nb[kSegPlanMaxQ8];
    __shared__ int32_t s_row_mode[kSegPlanMaxQ8];
    __shared__ int32_t s_slot[kSegPlanMaxQ8];
    __shared__ int32_t s_rq0[kSegPlanMaxQ8];
    __shared__ int32_t s_rlen[kSegPlanMaxQ8];
    __shared__ int64_t s_prefix[kSegPlanMaxQ8 + 1];
    __shared__ int s_end[kSegPlanMaxQ8];
    __shared__ int s_count;

    int active = 0;
    for (int i = threadIdx.x; i < nq; i += blockDim.x) {
        const int slot = tab.rows[i].slot;
        const int md = slot < 0 ? -1 : query_meta(scratch, i)->mode;
        const int nb = slot < 0 ? -1 : steps[(size_t) i * kStepCount + kStepNBid];
        s_row_slot[i] = slot;
        s_row_nb[i] = nb;
        s_row_mode[i] = md;
        active |= (slot >= 0 && md >= 0 && nb >= 0);
    }
    if (!__syncthreads_or(active)) return;
    if (threadIdx.x == 0) {
        s_prefix[0] = 0;
        int m = 0, start = 0;
        int64_t top = -1, total = 0;
        bool any_act = false;
        for (int i = 0; i < nq; ++i) {
            if (s_row_nb[i] > top) top = s_row_nb[i];
            any_act = any_act || (s_row_mode[i] >= 0);
            if (i + 1 < nq && i + 1 - start < 8 && s_row_slot[i + 1] == s_row_slot[i]) continue;
            const int64_t reach = top + 1 < max_blocks ? top + 1 : max_blocks;
            if (s_row_slot[i] >= 0 && any_act && reach > 0) {
                s_slot[m] = s_row_slot[i];
                s_rq0[m] = start;
                s_rlen[m] = i + 1 - start;
                total += reach;
                s_prefix[++m] = total;
            }
            start = i + 1;
            top = -1;
            any_act = false;
        }
        s_count = m;
    }
    __syncthreads();
    const int M = s_count;
    if (M == 0) return;
    int first = (int) blockIdx.x, local_bx = 0, local_gx = 1;
    if (M <= (int) gridDim.x) {
        const int rem = (int) gridDim.x - M;
        const int64_t tot = s_prefix[M];
        for (int k = threadIdx.x; k < M; k += blockDim.x)
            s_end[k] = (k == M - 1) ? (int) gridDim.x : (k + 1) + (int) (((int64_t) rem * s_prefix[k + 1]) / tot);
        __syncthreads();
        const int bx = (int) blockIdx.x;
        int lo = 0, hi = M - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_end[mid] <= bx) lo = mid + 1;
            else hi = mid;
        }
        const int start_cta = lo == 0 ? 0 : s_end[lo - 1];
        first = lo;
        local_bx = bx - start_cta;
        local_gx = s_end[lo] - start_cta;
    }
    for (int m = first; m < M; m += (int) gridDim.x) {
        const QsaSegSlot& sl = tab.slots[s_slot[m]];
        const int rq0 = s_rq0[m], rlen = s_rlen[m];
        if (rlen <= 4)
            scan_group_run<4>(sl.pooled, (int64_t) sl.pooled_stride, sl.idx_q8, (int64_t) sl.idx_q8_stride,
                              sl.dead, q_idx, steps, rq0, rlen, max_blocks, scores, scratch, local_bx, local_gx);
        else
            scan_group_run<8>(sl.pooled, (int64_t) sl.pooled_stride, sl.idx_q8, (int64_t) sl.idx_q8_stride,
                              sl.dead, q_idx, steps, rq0, rlen, max_blocks, scores, scratch, local_bx, local_gx);
    }
}

// ============================= Kernel 3: Refine + Exact Top-K =============================

__device__ void refine_topk_query_cta(int qi, const float* pooled, int64_t ps, const float* dead, const float* q_idx,
                                      const int32_t* steps, int64_t max_blocks, int64_t cap, float* scores,
                                      void* scratch, int32_t* ids) {
    __shared__ uint16_t s_unc[kQsaDecQ8CandCap];
    __shared__ uint32_t s_chosen[kSortCap];
    __shared__ uint32_t s_eq[kSortCap];
    __shared__ int hist[256];
    __shared__ int s_a[kRefThreads];
    __shared__ int s_b[kRefThreads];
    __shared__ int s_misc[2];
    __shared__ int s_unc_cnt, s_gt_cnt, s_gt_cells, s_eq_cnt, s_fallback;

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
    const int cand_cnt = meta->cand_cnt;
    const int cnt_cells = meta->cnt_cells_ge_F;
    const int bad = meta->bad;
    const int w_tail = n_kv - n_bid * R;

    if (mode == 1 && !bad && cnt_cells >= width && cand_cnt > 0 && cand_cnt <= kQsaDecQ8CandCap) {
        int32_t* cblk = query_cand_blk(scratch, qi);
        float* cL = query_cand_L(scratch, qi);
        float* cU = query_cand_U(scratch, qi);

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
                s_unc[pos] = (uint16_t) i;
            }
        }
        __syncthreads();
        const int unc_n = s_unc_cnt;

        // Exact FP32 rescore of uncertain blocks (8 warps in parallel).
        const float* qb = q_idx + (size_t) qi * IDX_HEADS * IDX_DIM + lane * 4;
        const float4 q0 = *reinterpret_cast<const float4*>(qb);
        const float4 q1 = *reinterpret_cast<const float4*>(qb + IDX_DIM);
        const float4 q2 = *reinterpret_cast<const float4*>(qb + 2 * IDX_DIM);
        const float4 q3 = *reinterpret_cast<const float4*>(qb + 3 * IDX_DIM);
        for (int u = warp; u < unc_n; u += (kRefThreads >> 5)) {
            const int idx = (int) s_unc[u];
            const int b = cblk[idx];
            const float* key = (b == n_bid) ? dead : pooled + (int64_t) b * ps;
            float sc = fp32_block_score_1q(key, q0, q1, q2, q3, lane);
            if (lane == 0) {
                if (b == n_bid && w_tail != 0) sc += 1e9f;
                cL[idx] = sc;
            }
        }
        __syncthreads();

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
            if (t == 0) {
                int acc = 0;
                for (int i = 0; i < kRefThreads; ++i) { const int c = s_a[i]; s_a[i] = acc; acc += c; }
            }
            __syncthreads();
            int wpos = s_a[t];
            for (int j = j0; j < j1; ++j) {
                const uint32_t entry = s_chosen[j];
                const int b = (int) (entry >> 3);
                const int take = (int) (entry & 7u);
                for (int c = 0; c < take; ++c) out[wpos++] = b * R + c;
            }
            return;
        }
    }

    // Fallback: mode == 0 already populated scores[qi]; otherwise compute exact FP32 scores into scores[qi] here.
    float* sc_row = scores + (size_t) qi * max_blocks;
    if (mode != 0) {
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
    cta_block_topk_from_scores(sc_row, n_kv, n_bid, (int) max_blocks, width, out, hist, s_a, s_b, s_misc);
}

__global__ void __launch_bounds__(kRefThreads, 2) q8_refine_topk_solo_kernel(const float* pooled, int64_t ps,
                                                                             const float* dead, const float* q_idx,
                                                                             const int32_t* steps, int nq,
                                                                             int64_t max_blocks, int64_t cap,
                                                                             float* scores, void* scratch,
                                                                             int32_t* ids) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi < nq) refine_topk_query_cta(qi, pooled, ps, dead, q_idx, steps, max_blocks, cap, scores, scratch, ids);
}

__global__ void __launch_bounds__(kRefThreads, 2) q8_refine_topk_seg_kernel(QsaSegTable tab, const float* q_idx,
                                                                            const int32_t* steps, int nq,
                                                                            int64_t max_blocks, int64_t cap,
                                                                            float* scores, void* scratch,
                                                                            int32_t* ids) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi < nq) {
        const int slot = tab.rows[qi].slot;
        if (slot >= 0) {
            const QsaSegSlot& sl = tab.slots[slot];
            refine_topk_query_cta(qi, sl.pooled, (int64_t) sl.pooled_stride, sl.dead, q_idx, steps, max_blocks, cap,
                                  scores, scratch, ids);
        }
    }
}

int scan_grid_ctas() {
    static std::atomic<int> grid_of[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); dev = 0; }
    int gx = grid_of[dev].load(std::memory_order_acquire);
    if (gx == 0) {
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        gx = 2 * (sms > 0 ? sms : 64);
        grid_of[dev].store(gx, std::memory_order_release);
    }
    return gx;
}

void check_q8_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        core::end_engine(1);
    }
}

}  // namespace

void qsa_idx_q8_quantize_range(const float* pooled, int64_t pooled_stride, uint8_t* q8, int64_t q8_stride,
                               int64_t b0, int64_t b1, int32_t* synced_dev, int32_t new_synced, void* stream) {
    if (q8 == nullptr || pooled == nullptr) return;
    if (b1 > b0) {
        const int64_t n = b1 - b0;
        const unsigned grid = (unsigned) ((n + 7) / 8);
        qsa_idx_q8_quantize_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, pooled_stride, q8, q8_stride, b0, b1);
        check_q8_launch("qsa_idx_q8_quantize");
    }
    if (synced_dev != nullptr) {
        qsa_idx_q8_set_synced_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(synced_dev, new_synced);
        check_q8_launch("qsa_idx_q8_set_synced");
    }
}

void qsa_idx_q8_set_synced(int32_t* synced_dev, int32_t val, void* stream) {
    if (synced_dev == nullptr) return;
    qsa_idx_q8_set_synced_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(synced_dev, val);
    check_q8_launch("qsa_idx_q8_set_synced");
}

void qsa_select_dec_q8_solo(const float* pooled, int64_t pooled_stride, const uint8_t* q8, int64_t q8_stride,
                            const int32_t* synced_dev, const float* dead, const float* q_idx, const int32_t* steps,
                            int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s,
                            float* scores, void* q8_scratch, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > kVerifySegMaxT ||
        q8_scratch == nullptr) {
        basalt::log::error("basalt", "qsa_select_dec_q8_solo: unsupported geometry or missing scratch");
        core::end_engine(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    launch_pdl(q8_sample_solo_kernel, dim3((unsigned) nq), dim3(kRefThreads), 0, cs,
               q8, q8_stride, synced_dev, q_idx, steps, (int) nq, max_blocks, q8_scratch);
    check_q8_launch("q8_sample_solo");

    const unsigned gx = (unsigned) scan_grid_ctas();
    auto go_scan = [&](auto kernel, dim3 grid) {
        launch_pdl(kernel, grid, dim3(kScanWarps * 32), 0, cs,
                   pooled, pooled_stride, q8, q8_stride, dead, q_idx, steps, (int) nq, max_blocks, scores, q8_scratch);
    };
    if (nq == 1) go_scan(q8_scan_solo_kernel<1>, dim3(gx, 1u));
    else if (nq <= 2) go_scan(q8_scan_solo_kernel<2>, dim3(gx, 1u));
    else if (nq <= 4) go_scan(q8_scan_solo_kernel<4>, dim3(gx, 1u));
    else if (nq <= 8) go_scan(q8_scan_solo_kernel<8>, dim3(gx, 1u));
    else {
        const unsigned rows = (unsigned) ((nq + 7) / 8);
        go_scan(q8_scan_solo_kernel<8>, dim3(gx / rows > 0 ? gx / rows : 1u, rows));
    }
    check_q8_launch("q8_scan_solo");

    launch_pdl(q8_refine_topk_solo_kernel, dim3((unsigned) nq), dim3(kRefThreads), 0, cs,
               pooled, pooled_stride, dead, q_idx, steps, (int) nq, max_blocks, cap, scores, q8_scratch, ids);
    check_q8_launch("q8_refine_topk_solo");
}

void qsa_select_dec_q8_seg(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, int64_t cap, const QsaShapes& s,
                           float* scores, void* q8_scratch, int32_t* ids, void* stream) {
    if (nq <= 0 || max_blocks <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || t.n_rows < nq ||
        q8_scratch == nullptr) {
        basalt::log::error("basalt", "qsa_select_dec_q8_seg: unsupported geometry or missing scratch");
        core::end_engine(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    const unsigned gx = (unsigned) scan_grid_ctas();
    for (int64_t off = 0; off < nq; off += kSegPlanMaxQ8) {
        QsaSegTable sub = t;
        sub.rows = t.rows + off;
        sub.n_rows = t.n_rows - (int) off;
        const int chunk = (int) (nq - off < kSegPlanMaxQ8 ? nq - off : kSegPlanMaxQ8);
        const float* qi = q_idx + (size_t) off * IDX_HEADS * IDX_DIM;
        const int32_t* st = steps + (size_t) off * kStepCount;
        float* sc = scores + (size_t) off * max_blocks;
        int32_t* id = ids + (size_t) off * cap;
        void* qs = reinterpret_cast<uint8_t*>(q8_scratch) + (size_t) off * qsa_dec_q8_query_bytes();

        launch_pdl(q8_sample_seg_kernel, dim3((unsigned) chunk), dim3(kRefThreads), 0, cs,
                   sub, qi, st, chunk, max_blocks, qs);
        check_q8_launch("q8_sample_seg");

        launch_pdl(q8_scan_seg_kernel, dim3(gx), dim3(kScanWarps * 32), 0, cs,
                   sub, qi, st, chunk, max_blocks, sc, qs);
        check_q8_launch("q8_scan_seg");

        launch_pdl(q8_refine_topk_seg_kernel, dim3((unsigned) chunk), dim3(kRefThreads), 0, cs,
                   sub, qi, st, chunk, max_blocks, cap, sc, qs, id);
        check_q8_launch("q8_refine_topk_seg");
    }
}

}  // namespace basalt::kernels
