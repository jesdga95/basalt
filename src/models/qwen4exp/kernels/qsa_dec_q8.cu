// src/models/qwen4exp/kernels/qsa_dec_q8.cu - exact two-pass INT8-g16 decode QSA block selection.
// Built WITHOUT --use_fast_math so IEEE-754 directed rounding (__fsub_rd, __fadd_ru, __fmaf_ru, __dadd_ru,
// __dmul_ru, __dsub_ru, __dsub_rd, __dsqrt_ru, __double2float_ru) produces rigorous score intervals enclosing
// block_scores_kernel bit for bit.
#include "basalt/models/qwen4exp/kernels/qsa_dec_q8.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "qsa_dec_q8_detail.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace basalt::kernels {
namespace {

// ============================= Quantize kernels (160 B INT8-g16, 64-block chunked) =============================

__global__ void __launch_bounds__(256) qsa_idx_q8_quantize_kernel(const float* __restrict__ pooled,
                                                                  int64_t pooled_stride, uint8_t* __restrict__ q8,
                                                                  int64_t q8_stride, int64_t b0, int64_t b1) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t b = b0 + (int64_t) blockIdx.x * 8 + warp;
    if (b >= b1) return;

    const float4 v = reinterpret_cast<const float4*>(pooled + b * pooled_stride)[lane];
    const bool all_fin = __all_sync(0xffffffffu, isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w));

    // Group-of-16 (4 consecutive lanes = lane >> 2) abs-max for symmetric signed INT8 [-127, 127].
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const __half sh = __float2half_rn((all_fin && am > 0.0f) ? (am / 127.0f) : 0.0f);
    const float sc = __half2float(sh);
    const bool sc_ok = all_fin && isfinite(sc);
    const float inv = (sc_ok && sc > 0.0f) ? (1.0f / sc) : 0.0f;

    auto qclamp = [&](float x) -> int {
        if (!sc_ok || sc <= 0.0f) return 0;
        const int q = __float2int_rn(x * inv);
        return q < -127 ? -127 : (q > 127 ? 127 : q);
    };
    const int q0 = qclamp(v.x), q1 = qclamp(v.y), q2 = qclamp(v.z), q3 = qclamp(v.w);
    uint32_t* dst = reinterpret_cast<uint32_t*>(q8_row_ptr(q8, q8_stride, b));
    dst[lane] = ((uint32_t) (uint8_t) (int8_t) q0) | (((uint32_t) (uint8_t) (int8_t) q1) << 8) |
                (((uint32_t) (uint8_t) (int8_t) q2) << 16) | (((uint32_t) (uint8_t) (int8_t) q3) << 24);

    double r2 = 0.0, k2 = 0.0;
    auto acc_elem = [&](float orig, int qv) {
        const double kh = (double) (sc_ok ? ((float) qv * sc) : 0.0f);
        const double e_hi = fmax(fabs(__dsub_ru((double) orig, kh)), fabs(__dsub_rd((double) orig, kh)));
        r2 = __dadd_ru(r2, __dmul_ru(e_hi, e_hi));
        k2 = __dadd_ru(k2, __dmul_ru(kh, kh));
    };
    acc_elem(v.x, q0); acc_elem(v.y, q1); acc_elem(v.z, q2); acc_elem(v.w, q3);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        r2 = __dadd_ru(r2, __shfl_xor_sync(0xffffffffu, r2, o));
        k2 = __dadd_ru(k2, __shfl_xor_sync(0xffffffffu, k2, o));
    }
    const bool all_sc_ok = __all_sync(0xffffffffu, sc_ok);
    const uint16_t sbits = sc_ok ? __half_as_ushort(sh) : (uint16_t) 0;
    const uint32_t s_lo = (uint32_t) __shfl_sync(0xffffffffu, sbits, (lane & 3) * 8);
    const uint32_t s_hi = (uint32_t) __shfl_sync(0xffffffffu, sbits, (lane & 3) * 8 + 4);
    if (lane < 4) dst[32 + lane] = s_lo | (s_hi << 16);
    if (lane == 0) {
        const float rn = __double2float_ru(__dsqrt_ru(r2)), kn = __double2float_ru(__dsqrt_ru(k2));
        float rn_eff = __fmaf_ru(kAccFactor, kn, rn);
        if (!all_sc_ok || !(rn <= FLT_MAX) || !(kn <= FLT_MAX) || !(rn_eff <= FLT_MAX))
            rn_eff = __int_as_float(0x7f800000);
        dst[36] = __float_as_uint(rn_eff);
        dst[37] = dst[38] = dst[39] = 0u;
    }
}

__global__ void __launch_bounds__(32) qsa_idx_q8_set_synced_kernel(int32_t* synced_dev, int32_t val) {
    if (threadIdx.x == 0) *synced_dev = val;
}

// ============================= Stage 1A: Shared-Query Multi-CTA Sample Eval =============================

template <int NQ, int WARPS>
__device__ __forceinline__ void sample_eval_group_run(const uint8_t* q8, int64_t q8_stride, const int32_t* synced_dev,
                                                      const float* q_idx, const int32_t* steps, int rq0, int rlen,
                                                      int64_t max_blocks, int min_active_blocks, void* scratch,
                                                      int local_bx, int local_gx, uint4* s_ring, float (*s_qn)[4],
                                                      int* s_mode, int* s_q8_safe, int* s_qbad, int* s_shared_meta,
                                                      unsigned* s_bad_mask) {
    constexpr int V = NQ * IDX_HEADS, STEP = 32 / V;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;

    // Step 1: check mode / q8_safe FIRST so short-context (mode <= 0) returns immediately without double norms.
    if (t == 0) {
        *s_bad_mask = 0u;
        const int synced = synced_dev != nullptr ? *synced_dev : 0;
        int any_cand = 0;
        for (int qi = 0; qi < rlen; ++qi) {
            s_qbad[qi] = 0;
            const int32_t* st = steps + (size_t) (rq0 + qi) * kStepCount;
            const int pos = st[kStepPos], n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
            if (n_kv <= width) {
                s_mode[qi] = -1; s_q8_safe[qi] = 0;
            } else {
                const int committed = pos > 0 ? (pos / R) : 0;
                int qs = min(min(synced, committed), min(n_bid, (int) (max_blocks - 1)));
                if (q8 == nullptr || qs < min_active_blocks) { s_mode[qi] = 0; s_q8_safe[qi] = 0; }
                else { s_mode[qi] = 1; s_q8_safe[qi] = qs; any_cand = 1; }
            }
        }
        s_shared_meta[0] = any_cand;
        if (!any_cand && local_bx == 0) {
            for (int qi = 0; qi < rlen; ++qi) {
                QueryMeta* m = query_meta(scratch, rq0 + qi);
                m->q8_safe = 0; m->mode = s_mode[qi]; m->sample_n = 0; m->sample_ctas = local_gx;
            }
        }
    }
    __syncthreads();
    if (!s_shared_meta[0]) {
        if (t < rlen && local_bx < kMaxSampleCtas) query_meta(scratch, rq0 + t)->cta_bad[local_bx] = 0;
        __syncthreads();
        return;
    }

    // Step 2: exact double L2 norms for active mode-1 query heads.
    for (int qh = warp; qh < rlen * IDX_HEADS; qh += WARPS) {
        const int qi = qh >> 2, h = qh & 3;
        if (s_mode[qi] != 1) continue;
        const float4 qv = *reinterpret_cast<const float4*>(q_idx + ((size_t) (rq0 + qi) * IDX_HEADS + h) * IDX_DIM + lane * 4);
        if (!__all_sync(0xffffffffu, isfinite(qv.x) && isfinite(qv.y) && isfinite(qv.z) && isfinite(qv.w))) {
            if (lane == 0) atomicExch(&s_qbad[qi], 1);
        } else {
            double s2 = __dadd_ru(__dadd_ru(__dmul_ru((double) qv.x, (double) qv.x), __dmul_ru((double) qv.y, (double) qv.y)),
                                  __dadd_ru(__dmul_ru((double) qv.z, (double) qv.z), __dmul_ru((double) qv.w, (double) qv.w)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s2 = __dadd_ru(s2, __shfl_xor_sync(0xffffffffu, s2, o));
            if (lane == 0) {
                const float qn = __double2float_ru(__dsqrt_ru(s2));
                if (!(qn <= FLT_MAX)) atomicExch(&s_qbad[qi], 1);
                s_qn[qi][h] = qn;
            }
        }
    }
    __syncthreads();

    if (t == 0) {
        int q8_lo = INT_MAX, any_q8 = 0;
        for (int qi = 0; qi < rlen; ++qi) {
            if (s_mode[qi] == 1 && s_qbad[qi] != 0) { s_mode[qi] = 0; s_q8_safe[qi] = 0; }
            if (s_mode[qi] == 1) { q8_lo = min(q8_lo, s_q8_safe[qi]); any_q8 = 1; }
        }
        const int stride = any_q8 ? max(1, q8_lo / kQsaDecQ8SampleM) : 1;
        const int m_n = any_q8 ? min(kQsaDecQ8SampleM, (q8_lo + stride - 1) / stride) : 0;
        s_shared_meta[0] = any_q8; s_shared_meta[1] = stride; s_shared_meta[2] = m_n;
        if (local_bx == 0) {
            for (int qi = 0; qi < rlen; ++qi) {
                QueryMeta* m = query_meta(scratch, rq0 + qi);
                m->qn[0] = s_qn[qi][0]; m->qn[1] = s_qn[qi][1]; m->qn[2] = s_qn[qi][2]; m->qn[3] = s_qn[qi][3];
                m->q8_safe = s_q8_safe[qi]; m->mode = s_mode[qi];
                m->sample_n = s_mode[qi] == 1 ? m_n : 0; m->sample_ctas = local_gx;
            }
        }
    }
    __syncthreads();
    if (!s_shared_meta[0]) {
        if (t < rlen && local_bx < kMaxSampleCtas) query_meta(scratch, rq0 + t)->cta_bad[local_bx] = s_qbad[t] ? 1 : 0;
        __syncthreads();
        return;
    }

    const int stride = s_shared_meta[1], m_n = s_shared_meta[2];
    float4 qr[NQ][IDX_HEADS];
    load_qr<NQ>(q_idx, rq0, rlen, lane, qr);

    const int mine = lane / (4 * STEP), hd = (lane / STEP) & 3;
    const bool active_mine = mine < rlen;
    const bool writer = (lane % (4 * STEP) == 0) && active_mine;
    const int my_mode = active_mine ? s_mode[mine] : -1;
    const float my_qnh = (my_mode == 1) ? s_qn[mine][hd] : 0.0f;
    uint32_t* my_samp = (writer && my_mode == 1) ? query_samp(scratch, rq0 + mine) : nullptr;

    const int wstride = local_gx * WARPS;
    int i = local_bx * WARPS + warp;
    if (i < m_n) {
        auto issue_s = [&](int sl, int idx) {
            if (idx < m_n && lane < kRowU4)
                cp_async16_q8(s_ring + (sl * WARPS + warp) * kRowU4 + lane,
                              q8_row_ptr(q8, q8_stride, (int64_t) idx * stride) + lane * 16);
            cp_async_commit_q8();
        };
        constexpr int kSampDepth = 4;
#pragma unroll
        for (int d = 0; d < kSampDepth; ++d) issue_s(d, i + d * wstride);
        for (int sl = 0; i < m_n; i += wstride, sl = (sl + 1 == kSampDepth) ? 0 : (sl + 1)) {
            cp_async_wait_q8<kSampDepth - 1>();
            __syncwarp();
            float4 k4; float rn_eff;
            load_q8_g16_row(reinterpret_cast<const uint8_t*>(s_ring + (sl * WARPS + warp) * kRowU4), lane, k4, rn_eff);
            __syncwarp();
            issue_s(sl, i + kSampDepth * wstride);

            const bool norm_ok = (rn_eff <= FLT_MAX) && (rn_eff >= 0.0f);
            const float dot = q8_warp_dot<NQ>(k4, qr, lane), eps_h = __fmaf_ru(rn_eff, my_qnh, kAbsSlack);
            const bool h_ok = norm_ok && (fabsf(dot) <= FLT_MAX) && (eps_h <= FLT_MAX);
            const float lh = h_ok ? fmaxf(0.0f, __fsub_rd(dot, eps_h)) : __int_as_float(0x7f800000);
            const float l1 = __shfl_down_sync(0xffffffffu, lh, STEP);
            const float l2 = __shfl_down_sync(0xffffffffu, lh, 2 * STEP);
            const float l3 = __shfl_down_sync(0xffffffffu, lh, 3 * STEP);
            if (writer && my_mode == 1) {
                const float Lb = __fmul_rd(__fadd_rd(__fadd_rd(__fadd_rd(lh, l1), l2), l3), kSumDown);
                const bool ok = (Lb <= FLT_MAX);
                my_samp[i] = ok ? order_key(Lb) : 0u;
                if (!ok) atomicOr(s_bad_mask, 1u << mine);
            }
        }
        cp_async_wait_q8<0>();
    }
    __syncthreads();
    if (t < rlen && local_bx < kMaxSampleCtas)
        query_meta(scratch, rq0 + t)->cta_bad[local_bx] = ((s_qbad[t] != 0) || (((*s_bad_mask >> t) & 1u) != 0u)) ? 1 : 0;
    __syncthreads();
}

template <int NQ, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 2) q8_sample_eval_solo_kernel(
    const uint8_t* q8, int64_t q8_stride, const int32_t* synced_dev, const float* q_idx,
    const int32_t* steps, int nq, int64_t max_blocks, int min_active_blocks, void* scratch) {
    pdl_wait(); pdl_launch_dependents();
    __shared__ __align__(16) uint4 s_ring[4 * WARPS * kRowU4];
    __shared__ float s_qn[NQ][4];
    __shared__ int s_mode[NQ], s_q8_safe[NQ], s_qbad[NQ], s_shared_meta[3];
    __shared__ unsigned s_bad_mask;
    const int rq0 = (int) blockIdx.y * NQ;
    if (rq0 < nq) {
        const int rlen = (nq - rq0 < NQ) ? (nq - rq0) : NQ;
        sample_eval_group_run<NQ, WARPS>(q8, q8_stride, synced_dev, q_idx, steps, rq0, rlen, max_blocks,
                                         min_active_blocks, scratch, (int) blockIdx.x, (int) gridDim.x, s_ring,
                                         s_qn, s_mode, s_q8_safe, s_qbad, s_shared_meta, &s_bad_mask);
    }
}

__global__ void __launch_bounds__(4 * 32, 2) q8_sample_eval_seg_kernel(
    QsaSegTable tab, const float* q_idx, const int32_t* steps, int nq, int64_t max_blocks,
    int min_active_blocks, void* scratch) {
    pdl_wait(); pdl_launch_dependents();
    if (nq <= 0 || max_blocks <= 0) return;
    __shared__ __align__(16) uint4 s_ring[4 * 4 * kRowU4];
    __shared__ float s_qn[8][4];
    __shared__ int s_mode[8], s_q8_safe[8], s_qbad[8], s_shared_meta[3];
    __shared__ unsigned s_bad_mask;
    __shared__ int32_t s_row_slot[kSegPlanMaxQ8], s_slot[kSegPlanMaxQ8], s_rq0[kSegPlanMaxQ8], s_rlen[kSegPlanMaxQ8];
    __shared__ int s_end[kSegPlanMaxQ8], s_count;

    for (int i = threadIdx.x; i < nq; i += blockDim.x) {
        const int slot = tab.rows[i].slot;
        s_row_slot[i] = slot;
        if (slot < 0 && blockIdx.x == 0) {
            QueryMeta* m = query_meta(scratch, i);
            m->mode = -1; m->q8_safe = 0; m->sample_n = 0; m->sample_ctas = 1; m->cta_bad[0] = 0;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) s_count = seg_build_groups<false>(nq, s_row_slot, nullptr, nullptr, 0, s_slot, s_rq0, s_rlen, nullptr);
    __syncthreads();
    if (s_count == 0) return;
    int first, local_bx, local_gx;
    seg_assign_cta(s_count, nullptr, s_end, first, local_bx, local_gx);
    for (int m = first; m < s_count; m += (int) gridDim.x) {
        const QsaSegSlot& sl = tab.slots[s_slot[m]];
        const int rq0 = s_rq0[m], rlen = s_rlen[m];
        if (rlen <= 4)
            sample_eval_group_run<4, 4>(sl.idx_q8, (int64_t) sl.idx_q8_stride, sl.idx_q8_synced, q_idx, steps, rq0,
                                        rlen, max_blocks, min_active_blocks, scratch, local_bx, local_gx, s_ring, s_qn,
                                        s_mode, s_q8_safe, s_qbad, s_shared_meta, &s_bad_mask);
        else
            sample_eval_group_run<8, 4>(sl.idx_q8, (int64_t) sl.idx_q8_stride, sl.idx_q8_synced, q_idx, steps, rq0,
                                        rlen, max_blocks, min_active_blocks, scratch, local_bx, local_gx, s_ring, s_qn,
                                        s_mode, s_q8_safe, s_qbad, s_shared_meta, &s_bad_mask);
    }
}

// ============================= Stage 1B: 256-Thread 2-Pass BF16 Sample Select =============================

__global__ void __launch_bounds__(kPrepThreads, 2) q8_sample_select_kernel(const int32_t* steps, int nq, void* scratch) {
    pdl_wait(); pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi >= nq) return;

    __shared__ int hist[kPrepWarps][256];
    __shared__ int s_digit, s_above, s_any_bad;
    const int t = threadIdx.x;
    QueryMeta* meta = query_meta(scratch, qi);
    if (t == 0) { meta->cnt_blocks_ge_F = 0; meta->cand_cnt = 0; meta->unc_n = 0; meta->need_fallback = 0; s_any_bad = 0; }
    __syncthreads();
    if (meta->mode != 1) { if (t == 0) meta->bad = 0; return; }

    if (t < min(meta->sample_ctas, kMaxSampleCtas) && meta->cta_bad[t] != 0) atomicExch(&s_any_bad, 1);
    __syncthreads();
    if (s_any_bad) { if (t == 0) { meta->mode = 0; meta->q8_safe = 0; meta->bad = 1; } return; }

    const int m_n = meta->sample_n;
    const uint32_t* g_samp = query_samp(scratch, qi);
    const int active = (m_n + kPrepThreads - 1) / kPrepThreads;
    uint32_t keys[kSampPerThread];
    uint32_t vmask = 0u;
#pragma unroll
    for (int j = 0; j < kSampPerThread; ++j) {
        const int i = j * kPrepThreads + t;
        keys[j] = i < m_n ? g_samp[i] : 0u;
        if (i < m_n) vmask |= (1u << j);
    }
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int n_bid = st[kStepNBid], width = st[kStepWidth], w_tail = st[kStepNKv] - n_bid * R;
    const int k_blk = (width - w_tail) / R;
    const float expected = ((float) k_blk * (float) m_n) / (float) meta->q8_safe;
    const int ks = max(1, min(m_n, (int) ceilf(1.08f * expected + 3.2f * sqrtf(expected) + 2.0f)));
    const uint32_t thr_k = cta_radix_select_reg<kPrepWarps, kSampPerThread, true, 2>(
        keys, vmask, active, -1, 0, ks, hist, s_digit, s_above);
    if (t == 0) { meta->F = key_to_float(thr_k); meta->bad = 0; }
}

// ============================= Stage 2: High-BW INT8-g16 Scan (3-shuffle fast-reject) =============================

template <int NQ, int WARPS>
__device__ __forceinline__ void scan_group_run(const float* pooled, int64_t ps, const uint8_t* q8, int64_t q8_stride,
                                               const float* dead, const float* q_idx, const int32_t* steps, int rq0,
                                               int rlen, int64_t max_blocks, float* scores, void* scratch,
                                               int local_bx, int local_gx, uint4* s_ring, int32_t* s_cblk,
                                               float* s_cL, float* s_cU) {
    constexpr int V = NQ * IDX_HEADS, STEP = 32 / V;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    bool any_q8 = false, any_fp32 = false;
    int64_t q8_lo = INT64_MAX, top_all = -1, low_all = INT64_MAX;
    for (int qi = 0; qi < rlen; ++qi) {
        const int qc = rq0 + qi;
        const QueryMeta* m = query_meta(scratch, qc);
        const int md = m->mode;
        if (md == 1) { any_q8 = true; if (m->q8_safe < q8_lo) q8_lo = m->q8_safe; }
        else if (md == 0) any_fp32 = true;
        if (md >= 0) {
            const int nb = steps[(size_t) qc * kStepCount + kStepNBid];
            if (nb > top_all) top_all = nb;
            if (nb < low_all) low_all = nb;
        }
    }
    if (!any_q8 && !any_fp32) return;

    float4 qr[NQ][IDX_HEADS];
    load_qr<NQ>(q_idx, rq0, rlen, lane, qr);

    const int mine = lane / (4 * STEP), hd = (lane / STEP) & 3;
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

    const int buf_off = writer ? ((warp * NQ + mine) * kCandBuf) : 0;
    int buf_n = 0;
    auto flush_buf = [&]() {
        if (writer && buf_n > 0) {
            const int base = atomicAdd(&my_meta->cand_cnt, buf_n);
            const int take = (base < kQsaDecQ8CandCap)
                                 ? ((base + buf_n <= kQsaDecQ8CandCap) ? buf_n : (kQsaDecQ8CandCap - base))
                                 : 0;
            for (int j = 0; j < take; ++j) {
                my_cblk[base + j] = s_cblk[buf_off + j];
                my_cL[base + j] = s_cL[buf_off + j];
                my_cU[base + j] = s_cU[buf_off + j];
            }
            buf_n = 0;
        }
    };
    auto push_cand = [&](int32_t blk, float lb, float ub) {
        s_cblk[buf_off + buf_n] = blk; s_cL[buf_off + buf_n] = lb; s_cU[buf_off + buf_n] = ub;
        if (++buf_n == kCandBuf) flush_buf();
    };

    const int64_t lim = top_all < (max_blocks - 1) ? top_all : (max_blocks - 1);
    const int64_t wstride = (int64_t) local_gx * WARPS;
    int64_t b = (int64_t) local_bx * WARPS + warp;

    if (any_q8 && !any_fp32) {
        int local_ge_F = 0;
        const int64_t q8_lim = q8_lo < (lim + 1) ? q8_lo : (lim + 1);
        if (b < q8_lim) {
            auto issue_q8 = [&](int sl, int64_t kb) {
                if (kb < q8_lim && lane < kRowU4)
                    cp_async16_q8(s_ring + (sl * WARPS + warp) * kRowU4 + lane, q8_row_ptr(q8, q8_stride, kb) + lane * 16);
                cp_async_commit_q8();
            };
#pragma unroll
            for (int i = 0; i < kScanDepth; ++i) issue_q8(i, b + (int64_t) i * wstride);
            for (int sl = 0; b < q8_lim; b += wstride, sl = (sl + 1 == kScanDepth) ? 0 : (sl + 1)) {
                cp_async_wait_q8<kScanDepth - 1>();
                __syncwarp();
                float4 k4; float rn_eff;
                load_q8_g16_row(reinterpret_cast<const uint8_t*>(s_ring + (sl * WARPS + warp) * kRowU4), lane, k4, rn_eff);
                __syncwarp();
                issue_q8(sl, b + (int64_t) kScanDepth * wstride);

                const bool norm_ok = (rn_eff <= FLT_MAX) && (rn_eff >= 0.0f);
                const float dot = q8_warp_dot<NQ>(k4, qr, lane), eps_h = __fmaf_ru(rn_eff, my_qnh, kAbsSlack);
                const bool h_ok = norm_ok && (fabsf(dot) <= FLT_MAX) && (eps_h <= FLT_MAX);
                const float uh = h_ok ? fmaxf(0.0f, __fadd_ru(dot, eps_h)) : __int_as_float(0x7f800000);
                const float u1 = __shfl_down_sync(0xffffffffu, uh, STEP);
                const float u2 = __shfl_down_sync(0xffffffffu, uh, 2 * STEP);
                const float u3 = __shfl_down_sync(0xffffffffu, uh, 3 * STEP);
                float Ub = 0.0f;
                bool need_l = false;
                if (writer && my_mode == 1) {
                    Ub = __fmul_ru(__fadd_ru(__fadd_ru(__fadd_ru(uh, u1), u2), u3), kSumUp);
                    need_l = !(Ub < my_F);
                }
                if (__any_sync(0xffffffffu, need_l)) {
                    const float lh = h_ok ? fmaxf(0.0f, __fsub_rd(dot, eps_h)) : 0.0f;
                    const float l1 = __shfl_down_sync(0xffffffffu, lh, STEP);
                    const float l2 = __shfl_down_sync(0xffffffffu, lh, 2 * STEP);
                    const float l3 = __shfl_down_sync(0xffffffffu, lh, 3 * STEP);
                    if (need_l) {
                        const float Lb = __fmul_rd(__fadd_rd(__fadd_rd(__fadd_rd(lh, l1), l2), l3), kSumDown);
                        if (!(Ub <= FLT_MAX) || !(Lb <= FLT_MAX)) atomicExch(&my_meta->bad, 1);
                        else { if (Lb >= my_F) ++local_ge_F; push_cand((int32_t) b, Lb, Ub); }
                    }
                }
            }
            cp_async_wait_q8<0>();
        }
        // Un-synced complete tail blocks [q8_lim, min(top_all, max_blocks)) scored directly in exact FP32
        // (the visible unfinished block n_bid is always kept unconditionally by emit_topk).
        const int64_t tail_lim = top_all < max_blocks ? top_all : max_blocks;
        for (; b < tail_lim; b += wstride) {
            const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * ps + lane * 4);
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
            const float sc = shfl_sum4<STEP>(x[0] > 0.0f ? x[0] : 0.0f);
            if (writer && my_mode == 1 && b < my_nbid) {
                if (!isfinite(sc)) atomicExch(&my_meta->bad, 1);
                else if (sc >= my_F) { ++local_ge_F; push_cand((int32_t) b, sc, sc); }
            }
        }
        flush_buf();
        if (writer && my_mode == 1 && local_ge_F > 0) atomicAdd(&my_meta->cnt_blocks_ge_F, local_ge_F);
        return;
    }

    // Short-context or mixed FP32 path (exact block_scores_rg / block_scores_seg arithmetic with prefetch).
    int local_ge_F = 0;
    if (b <= lim) {
        float4 nxt_key = (b < top_all) ? *reinterpret_cast<const float4*>(pooled + b * ps + lane * 4)
                                       : *reinterpret_cast<const float4*>(dead + lane * 4);
        for (; b <= lim; b += wstride) {
            const float4 key = nxt_key;
            if (b + wstride <= lim) {
                const int64_t bn = b + wstride;
                nxt_key = (bn < top_all) ? *reinterpret_cast<const float4*>(pooled + bn * ps + lane * 4)
                                         : *reinterpret_cast<const float4*>(dead + lane * 4);
            }
            float x[V];
            const bool need_tail = (b >= low_all && b < top_all);
#pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                float4 k4 = key;
                if (need_tail && qi < rlen && b == steps[(size_t) (rq0 + qi) * kStepCount + kStepNBid])
                    k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float4 q4 = qr[qi][h];
                    x[qi * IDX_HEADS + h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                }
            }
            XorTreeQ8<V, 16>::run(x, lane);
            float sc = shfl_sum4<STEP>(x[0] > 0.0f ? x[0] : 0.0f);
            if (writer && b <= my_nbid) {
                if (my_mode == 0) {
                    if (b == my_nbid && my_w_tail != 0) sc += 1e9f;
                    scores[(size_t) (rq0 + mine) * max_blocks + b] = sc;
                } else if (my_mode == 1 && b < my_nbid) {
                    if (!isfinite(sc)) atomicExch(&my_meta->bad, 1);
                    else if (sc >= my_F) { ++local_ge_F; push_cand((int32_t) b, sc, sc); }
                }
            }
        }
    }
    flush_buf();
    if (writer && my_mode == 1 && local_ge_F > 0) atomicAdd(&my_meta->cnt_blocks_ge_F, local_ge_F);
}

template <int NQ, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 2) q8_scan_solo_kernel(const float* pooled, int64_t ps,
                                                                     const uint8_t* q8, int64_t q8_stride,
                                                                     const float* dead, const float* q_idx,
                                                                     const int32_t* steps, int nq, int64_t max_blocks,
                                                                     float* scores, void* scratch) {
    pdl_wait(); pdl_launch_dependents();
    __shared__ __align__(16) uint4 s_ring[kScanDepth * WARPS * kRowU4];
    __shared__ int32_t s_cblk[WARPS * NQ * kCandBuf];
    __shared__ float s_cL[WARPS * NQ * kCandBuf], s_cU[WARPS * NQ * kCandBuf];
    const int rq0 = (int) blockIdx.y * NQ;
    if (rq0 < nq) {
        const int rlen = (nq - rq0 < NQ) ? (nq - rq0) : NQ;
        scan_group_run<NQ, WARPS>(pooled, ps, q8, q8_stride, dead, q_idx, steps, rq0, rlen, max_blocks,
                                  scores, scratch, (int) blockIdx.x, (int) gridDim.x, s_ring, s_cblk, s_cL, s_cU);
    }
}

__global__ void __launch_bounds__(4 * 32, 2) q8_scan_seg_kernel(QsaSegTable tab, const float* q_idx,
                                                                const int32_t* steps, int nq, int64_t max_blocks,
                                                                float* scores, void* scratch) {
    pdl_wait(); pdl_launch_dependents();
    if (nq <= 0 || max_blocks <= 0) return;
    __shared__ __align__(16) uint4 s_ring[kScanDepth * 4 * kRowU4];
    __shared__ int32_t s_cblk[4 * 8 * kCandBuf];
    __shared__ float s_cL[4 * 8 * kCandBuf], s_cU[4 * 8 * kCandBuf];
    __shared__ int32_t s_row_slot[kSegPlanMaxQ8], s_row_nb[kSegPlanMaxQ8], s_row_mode[kSegPlanMaxQ8];
    __shared__ int32_t s_slot[kSegPlanMaxQ8], s_rq0[kSegPlanMaxQ8], s_rlen[kSegPlanMaxQ8];
    __shared__ int64_t s_prefix[kSegPlanMaxQ8 + 1];
    __shared__ int s_end[kSegPlanMaxQ8], s_count;

    int active = 0;
    for (int i = threadIdx.x; i < nq; i += blockDim.x) {
        const int slot = tab.rows[i].slot;
        const int md = slot < 0 ? -1 : query_meta(scratch, i)->mode;
        const int nb = slot < 0 ? -1 : steps[(size_t) i * kStepCount + kStepNBid];
        s_row_slot[i] = slot; s_row_nb[i] = nb; s_row_mode[i] = md;
        active |= (slot >= 0 && md >= 0 && nb >= 0);
    }
    if (!__syncthreads_or(active)) return;
    if (threadIdx.x == 0)
        s_count = seg_build_groups<true>(nq, s_row_slot, s_row_nb, s_row_mode, max_blocks, s_slot, s_rq0, s_rlen, s_prefix);
    __syncthreads();
    if (s_count == 0) return;
    int first, local_bx, local_gx;
    seg_assign_cta(s_count, s_prefix, s_end, first, local_bx, local_gx);
    for (int m = first; m < s_count; m += (int) gridDim.x) {
        const QsaSegSlot& sl = tab.slots[s_slot[m]];
        const int rq0 = s_rq0[m], rlen = s_rlen[m];
        if (rlen <= 4)
            scan_group_run<4, 4>(sl.pooled, (int64_t) sl.pooled_stride, sl.idx_q8, (int64_t) sl.idx_q8_stride,
                                 sl.dead, q_idx, steps, rq0, rlen, max_blocks, scores, scratch, local_bx, local_gx,
                                 s_ring, s_cblk, s_cL, s_cU);
        else
            scan_group_run<8, 4>(sl.pooled, (int64_t) sl.pooled_stride, sl.idx_q8, (int64_t) sl.idx_q8_stride,
                                 sl.dead, q_idx, steps, rq0, rlen, max_blocks, scores, scratch, local_bx, local_gx,
                                 s_ring, s_cblk, s_cL, s_cU);
        __syncthreads();
    }
}

// ============================= Per-Device SM & L2 Cache Caps =============================

struct DevCaps { int sms, l2; double b_eff; };

int q8_cur_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); dev = 0; }
    return dev;
}

DevCaps q8_dev_caps(int dev) {
    static std::atomic<int> sms_of[64], l2_of[64];
    static std::atomic<uint64_t> beff_of[64];
    if (dev < 0 || dev >= 64) dev = 0;
    int sms = sms_of[dev].load(std::memory_order_acquire);
    if (sms == 0) {
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
            cudaGetLastError(); sms = 48;
        }
        int l2 = 0, khz = 0, bits = 0, integ = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) {
            cudaGetLastError(); l2 = 0;
        }
        if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, dev) != cudaSuccess) {
            cudaGetLastError(); khz = 0;
        }
        if (cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, dev) != cudaSuccess) {
            cudaGetLastError(); bits = 0;
        }
        if (cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev) != cudaSuccess) {
            cudaGetLastError(); integ = 0;
        }
        // Match core::device_mem_bytes(); on integrated LPDDR5X GPUs, cudaDevAttrMemoryClockRate reports the
        // effective MT/s transfer rate rather than half-clock, so 2*clk*bus/8 is 2x peak bandwidth.
        double b_peak = (khz > 0 && bits > 0) ? (2.0 * (double) khz * 1e3 * (double) bits / 8.0) : 0.0;
        if (integ != 0 && b_peak > 0.0) b_peak *= 0.5;
        const double b_eff = b_peak > 0.0 ? (0.75 * b_peak) : 0.0;
        uint64_t beff_bits = 0;
        std::memcpy(&beff_bits, &b_eff, sizeof(beff_bits));
        l2_of[dev].store(l2, std::memory_order_relaxed);
        beff_of[dev].store(beff_bits, std::memory_order_relaxed);
        sms_of[dev].store(sms, std::memory_order_release);
        return DevCaps{sms, l2, b_eff};
    }
    const int l2 = l2_of[dev].load(std::memory_order_relaxed);
    const uint64_t beff_bits = beff_of[dev].load(std::memory_order_relaxed);
    double b_eff = 0.0;
    std::memcpy(&b_eff, &beff_bits, sizeof(b_eff));
    return DevCaps{sms, l2, b_eff};
}

int64_t q8_min_blocks_for(const DevCaps& dc, int nq) {
    const int64_t l2_blocks = dc.l2 / 3072;
    int64_t minb = l2_blocks > kQsaDecQ8MinActiveBlocks ? l2_blocks : kQsaDecQ8MinActiveBlocks;
    if (dc.b_eff > 0.0) {
        const int q = nq < 1 ? 1 : (nq > 8 ? 8 : nq);
        // Fixed 6-launch + per-query overhead vs 352 B/block compulsory DRAM saving (512 - 160 B).
        const double t_ovh_s = (16.0 + 3.0 * (double) (q - 1)) * 1e-6;
        const int64_t bw_blocks = (int64_t) std::ceil(t_ovh_s * dc.b_eff / (double) (512 - kQsaDecQ8RowBytes));
        if (bw_blocks > minb) minb = bw_blocks;
    }
    return minb;
}

int clamp_ctas(int want, int lo, int hi) { return want < lo ? lo : (want > hi ? hi : want); }

void check_q8_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        core::end_engine(1);
    }
}

}  // namespace

int64_t qsa_dec_q8_min_active_blocks(int dev, int nq) {
    if (dev < 0 || dev >= 64) dev = q8_cur_dev();
    return q8_min_blocks_for(q8_dev_caps(dev), nq);
}

void qsa_idx_q8_quantize_range(const float* pooled, int64_t pooled_stride, uint8_t* q8, int64_t q8_stride,
                               int64_t b0, int64_t b1, int32_t* synced_dev, int32_t new_synced, void* stream) {
    if (q8 == nullptr || pooled == nullptr) return;
    if (b1 > b0) {
        const unsigned grid = (unsigned) ((b1 - b0 + 7) / 8);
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
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > kVerifySegMaxT || !q8_scratch) {
        basalt::log::error("basalt", "qsa_select_dec_q8_solo: unsupported geometry or missing scratch");
        core::end_engine(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    const DevCaps dc = q8_dev_caps(q8_cur_dev());
    const int min_active = (int) std::min<int64_t>(q8_min_blocks_for(dc, (int) nq), INT32_MAX);
    const int gx = 2 * dc.sms, s_ctas = clamp_ctas(gx, 1, kMaxSampleCtas), r_ctas = clamp_ctas(gx / (int) nq, 1, gx);

    auto go_samp = [&](auto kernel, dim3 grid, int warps) {
        launch_pdl(kernel, grid, dim3((unsigned) (warps * 32)), 0, cs,
                   q8, q8_stride, synced_dev, q_idx, steps, (int) nq, max_blocks, min_active, q8_scratch);
    };
    if (nq == 1) go_samp(q8_sample_eval_solo_kernel<1, 8>, dim3((unsigned) s_ctas, 1u), 8);
    else if (nq <= 2) go_samp(q8_sample_eval_solo_kernel<2, 8>, dim3((unsigned) s_ctas, 1u), 8);
    else if (nq <= 4) go_samp(q8_sample_eval_solo_kernel<4, 4>, dim3((unsigned) s_ctas, 1u), 4);
    else {
        const unsigned rows = (unsigned) ((nq + 3) / 4);
        go_samp(q8_sample_eval_solo_kernel<4, 4>, dim3((unsigned) clamp_ctas(gx / (int) rows, 1, kMaxSampleCtas), rows), 4);
    }
    check_q8_launch("q8_sample_eval_solo");

    launch_pdl(q8_sample_select_kernel, dim3((unsigned) nq), dim3(kPrepThreads), 0, cs, steps, (int) nq, q8_scratch);
    check_q8_launch("q8_sample_select_solo");

    auto go_scan = [&](auto kernel, dim3 grid, int warps) {
        launch_pdl(kernel, grid, dim3((unsigned) (warps * 32)), 0, cs,
                   pooled, pooled_stride, q8, q8_stride, dead, q_idx, steps, (int) nq, max_blocks, scores, q8_scratch);
    };
    if (nq == 1) go_scan(q8_scan_solo_kernel<1, 8>, dim3((unsigned) gx, 1u), 8);
    else if (nq <= 2) go_scan(q8_scan_solo_kernel<2, 8>, dim3((unsigned) gx, 1u), 8);
    else if (nq <= 4) go_scan(q8_scan_solo_kernel<4, 4>, dim3((unsigned) gx, 1u), 4);
    else if (nq <= 8) go_scan(q8_scan_solo_kernel<8, 4>, dim3((unsigned) gx, 1u), 4);
    else {
        const unsigned rows = (unsigned) ((nq + 7) / 8);
        go_scan(q8_scan_solo_kernel<8, 4>, dim3((unsigned) std::max(1, gx / (int) rows), rows), 4);
    }
    check_q8_launch("q8_scan_solo");

    launch_pdl(q8_prep_uncertain_kernel, dim3((unsigned) nq), dim3(kPrepThreads), 0, cs, steps, (int) nq, q8_scratch);
    check_q8_launch("q8_prep_uncertain_solo");

    launch_pdl(q8_rescore_solo_kernel, dim3((unsigned) r_ctas, (unsigned) nq), dim3(kRescoreThreads), 0, cs,
               pooled, pooled_stride, dead, q_idx, steps, (int) nq, max_blocks, scores, q8_scratch);
    check_q8_launch("q8_rescore_solo");

    launch_pdl(q8_emit_topk_solo_kernel, dim3((unsigned) nq), dim3(kEmitThreads), 0, cs,
               pooled, pooled_stride, dead, q_idx, steps, (int) nq, max_blocks, cap, scores, q8_scratch, ids);
    check_q8_launch("q8_emit_topk_solo");
}

void qsa_select_dec_q8_seg(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, int64_t cap, const QsaShapes& s,
                           float* scores, void* q8_scratch, int32_t* ids, void* stream) {
    if (nq <= 0 || max_blocks <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || t.n_rows < nq || !q8_scratch) {
        basalt::log::error("basalt", "qsa_select_dec_q8_seg: unsupported geometry or missing scratch");
        core::end_engine(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    const DevCaps dc = q8_dev_caps(q8_cur_dev());
    const int gx = 2 * dc.sms, s_ctas = clamp_ctas(gx, 1, kMaxSampleCtas);
    for (int64_t off = 0; off < nq; off += kSegPlanMaxQ8) {
        QsaSegTable sub = t;
        sub.rows = t.rows + off;
        sub.n_rows = t.n_rows - (int) off;
        const int chunk = (int) std::min<int64_t>(nq - off, kSegPlanMaxQ8);
        const int min_active = (int) std::min<int64_t>(q8_min_blocks_for(dc, chunk), INT32_MAX);
        const float* qi = q_idx + (size_t) off * IDX_HEADS * IDX_DIM;
        const int32_t* st = steps + (size_t) off * kStepCount;
        float* sc = scores + (size_t) off * max_blocks;
        int32_t* id = ids + (size_t) off * cap;
        void* qs = reinterpret_cast<uint8_t*>(q8_scratch) + (size_t) off * qsa_dec_q8_query_bytes();
        const int r_ctas = clamp_ctas(gx / chunk, 1, gx);

        launch_pdl(q8_sample_eval_seg_kernel, dim3((unsigned) s_ctas), dim3(4 * 32), 0, cs,
                   sub, qi, st, chunk, max_blocks, min_active, qs);
        check_q8_launch("q8_sample_eval_seg");

        launch_pdl(q8_sample_select_kernel, dim3((unsigned) chunk), dim3(kPrepThreads), 0, cs, st, chunk, qs);
        check_q8_launch("q8_sample_select_seg");

        launch_pdl(q8_scan_seg_kernel, dim3((unsigned) gx), dim3(4 * 32), 0, cs, sub, qi, st, chunk, max_blocks, sc, qs);
        check_q8_launch("q8_scan_seg");

        launch_pdl(q8_prep_uncertain_kernel, dim3((unsigned) chunk), dim3(kPrepThreads), 0, cs, st, chunk, qs);
        check_q8_launch("q8_prep_uncertain_seg");

        launch_pdl(q8_rescore_seg_kernel, dim3((unsigned) r_ctas, (unsigned) chunk), dim3(kRescoreThreads), 0, cs,
                   sub, qi, st, chunk, max_blocks, sc, qs);
        check_q8_launch("q8_rescore_seg");

        launch_pdl(q8_emit_topk_seg_kernel, dim3((unsigned) chunk), dim3(kEmitThreads), 0, cs,
                   sub, qi, st, chunk, max_blocks, cap, sc, qs, id);
        check_q8_launch("q8_emit_topk_seg");
    }
}

}  // namespace basalt::kernels
