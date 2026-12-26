// src/models/deepseek41/dspark_head_screen.cu - Q8_0 Markov candidate screening, deterministic radix-capped selection,
// exact BF16 candidate rescoring, and greedy/stochastic draw for DSpark (see dspark_head_1bit.hpp).
#include "models/deepseek41/dspark_head_1bit.hpp"

#include "../../kernels/cuda/philox.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kNIn = kDsparkHead1BitNIn;
constexpr int kXBlk = kNIn / 32;
constexpr int kMarkovRank = 256;
constexpr int kMarkovQ80RowBytes = (kMarkovRank / 32) * 34;

constexpr int kMaxScreenBlocks = 512;
constexpr int kMaxSelectBlocks = 64;
constexpr int kRawCandCap = 4096;
constexpr int kScreenHist = 1024;
constexpr float kScreenBin = 2.0f;  // 0.5-logit bins across [-256, +256]
constexpr int kScreenKeep = kDsparkQMax;
constexpr int kScreenTargetChunks = 2048;
constexpr float kDeltaGreedy = 6.0f;
constexpr float kDeltaStoch = 3.0f;

struct Q81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

struct ScreenWs {
    unsigned hist[kDsparkMaxBatchSlots][kScreenHist];
    float bmax[kDsparkMaxBatchSlots][kMaxScreenBlocks];
    float thr[kDsparkMaxBatchSlots];
    int32_t cand_ids[kDsparkMaxBatchSlots][kDsparkScreenMaxCandStoch];
    float cand_scores[kDsparkMaxBatchSlots][kDsparkScreenMaxCandStoch];
    int32_t cand_cnt[kDsparkMaxBatchSlots];
    int32_t raw_ids[kDsparkMaxBatchSlots][kRawCandCap];
    float raw_vals[kDsparkMaxBatchSlots][kRawCandCap];
    unsigned raw_cnt[kDsparkMaxBatchSlots];
    unsigned sel_done[kDsparkMaxBatchSlots];
    unsigned done;
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__device__ __forceinline__ bool score_better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ int load_b2_ldg(const void* p) {
    const uint16_t* u = static_cast<const uint16_t*>(p);
    return (int) __ldg(u) | ((int) __ldg(u + 1) << 16);
}

// ---- 1. Gather w1 (once per slot from host-mapped or device memory) + conf + Q8_1(w1) ----

__device__ __forceinline__ void markov_gather_conf_dev(const uint16_t* __restrict__ w1,
                                                       const float* __restrict__ conf_w_tail,
                                                       const float* __restrict__ conf_hp,
                                                       const int32_t* __restrict__ tok_batch, int tok_stride,
                                                       int step_i, int conf_stride, float* __restrict__ w1_f32,
                                                       Q81Block* __restrict__ w1_q8, float* __restrict__ dconf, int s) {
    __shared__ float red[8];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int32_t prev_tok = tok_batch[(size_t) s * tok_stride + step_i];
    const float v = __uint_as_float((uint32_t) w1[(size_t) prev_tok * kMarkovRank + tid] << 16);
    w1_f32[(size_t) s * kMarkovRank + tid] = v;

    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv = d > 0.0f ? 127.0f / amax : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    Q81Block& dst = w1_q8[(size_t) s * 8 + warp];
    dst.qs[lane] = (int8_t) q;
    int sum = q;
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) dst.ds = __halves2half2(__float2half(d), __float2half(d * (float) sum));

    if (dconf && conf_w_tail && conf_hp) {
        const float* chp = conf_hp + ((size_t) s * conf_stride + step_i) * kMarkovRank;
        const float cs = warp_sum(chp[tid] + conf_w_tail[tid] * v);
        if (lane == 0) red[warp] = cs;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += red[w];
            dconf[(size_t) s * conf_stride + step_i] = 1.0f / (1.0f + expf(-tot));
        }
    }
}

__global__ void __launch_bounds__(256)
k_markov_gather_conf(const uint16_t* __restrict__ w1, const float* __restrict__ conf_w_tail,
                     const float* __restrict__ conf_hp, const int32_t* __restrict__ tok_batch, int tok_stride,
                     int step_i, int conf_stride, float* __restrict__ w1_f32, Q81Block* __restrict__ w1_q8,
                     float* __restrict__ dconf) {
    markov_gather_conf_dev(w1, conf_w_tail, conf_hp, tok_batch, tok_stride, step_i, conf_stride, w1_f32, w1_q8, dconf,
                           (int) blockIdx.x);
}

// ---- 2. Q8_0 Markov screen + threshold computation ----

__device__ __forceinline__ void emit_hist_bin(float vmax, unsigned* hist_row) {
    if (vmax > __int_as_float(0xff800000)) {
        const int bin = min(kScreenHist - 1, max(0, (int) floorf(vmax * kScreenBin) + kScreenHist / 2));
        atomicAdd(&hist_row[bin], 1u);
    }
}

__device__ __forceinline__ void finalize_screen_thr(ScreenWs* __restrict__ ws, int n_slots, bool stochastic, int warp,
                                                    int lane) {
    const float ninf = __int_as_float(0xff800000);
    for (int s = warp; s < n_slots; s += 8) {
        float gmax = ninf;
        for (int b = lane; b < (int) gridDim.x; b += 32) {
            const float v = *(volatile float*) &ws->bmax[s][b];
            if (v > gmax) gmax = v;
        }
        gmax = warp_max(gmax);
        if (!stochastic) {
            if (lane == 0) ws->thr[s] = gmax > ninf ? (gmax - kDeltaGreedy) : ninf;
            continue;
        }
        unsigned run = 0u, row_v = 0u;
        int row = -1;
#pragma unroll 1
        for (int i = kScreenHist / 32 - 1; i >= 0; --i) {
            const unsigned vi = __ldcg(&ws->hist[s][i * 32 + lane]);
            const unsigned tot = __reduce_add_sync(0xffffffffu, vi);
            if (run + tot >= (unsigned) kScreenKeep) {
                row = i;
                row_v = vi;
                break;
            }
            run += tot;
        }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= (unsigned) kScreenKeep);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (lane == 0) {
            if (!(gmax > ninf)) {
                ws->thr[s] = ninf;
            } else {
                const float hthr = bin > 0 ? ((float) (bin - kScreenHist / 2) / kScreenBin - kDeltaStoch) : ninf;
                ws->thr[s] = fminf(gmax - kDeltaGreedy, hthr);
            }
        }
        for (int i = lane; i < kScreenHist; i += 32) ws->hist[s][i] = 0u;
    }
}

__device__ __forceinline__ void markov_screen_q8_0_solo_dev(const uint8_t* __restrict__ w2_q8,
                                                            const Q81Block* __restrict__ w1_q8,
                                                            const float* __restrict__ approx_logits, int n_vocab,
                                                            bool aligned4, bool stochastic, float* __restrict__ col,
                                                            ScreenWs* __restrict__ ws) {
    constexpr int kUnroll = 4;
    __shared__ float swmax[8];
    __shared__ bool last;

    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blk = lane >> 2, sub = lane & 3;
    const int* xp = reinterpret_cast<const int*>(w1_q8[blk].qs);
    const int xq0 = __ldg(xp + 2 * sub);
    const int xq1 = __ldg(xp + 2 * sub + 1);
    const float xd = __low2float(w1_q8[blk].ds);

    const int warp_id = (int) blockIdx.x * 8 + warp;
    const int total_warps = (int) gridDim.x * 8;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    const int blk_off = blk * 34, q_off = blk_off + 2 + sub * 8;
    const int iters_per_warp = max(1, n_vocab / max(1, step_v));
    const int chunks_per_warp = max(1, (kScreenTargetChunks + total_warps - 1) / total_warps);
    const int chunk_iters = max(1, iters_per_warp / chunks_per_warp);

    const float ninf = __int_as_float(0xff800000);
    float wmax = ninf, cmax = ninf;
    int sub_it = 0;

    int v = warp_id * kUnroll;
    for (; v < limit_u; v += step_v) {
        float lv[kUnroll];
        if (lane == 0) {
            if (aligned4) {
                const float4 f4 = __ldg(reinterpret_cast<const float4*>(approx_logits + v));
                lv[0] = f4.x; lv[1] = f4.y; lv[2] = f4.z; lv[3] = f4.w;
            } else {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) lv[u] = __ldg(approx_logits + v + u);
            }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const uint8_t* row = w2_q8 + (size_t) (v + u) * kMarkovQ80RowBytes;
            const uint16_t db = __ldg(reinterpret_cast<const uint16_t*>(row + blk_off));
            int p = __dp4a(load_b2_ldg(row + q_off), xq0, 0);
            p = __dp4a(load_b2_ldg(row + q_off + 4), xq1, p);
            const float acc = warp_sum((__half2float(__ushort_as_half(db)) * xd) * (float) p);
            if (lane == 0) {
                const float val = lv[u] + acc;
                col[v + u] = val;
                if (val > wmax) wmax = val;
                if (stochastic && val > cmax) cmax = val;
            }
        }
        if (stochastic && ++sub_it == chunk_iters) {
            if (lane == 0) emit_hist_bin(cmax, ws->hist[0]);
            cmax = ninf;
            sub_it = 0;
        }
    }
    for (; v < n_vocab; ++v) {
        const uint8_t* row = w2_q8 + (size_t) v * kMarkovQ80RowBytes;
        const uint16_t db = __ldg(reinterpret_cast<const uint16_t*>(row + blk_off));
        int p = __dp4a(load_b2_ldg(row + q_off), xq0, 0);
        p = __dp4a(load_b2_ldg(row + q_off + 4), xq1, p);
        const float acc = warp_sum((__half2float(__ushort_as_half(db)) * xd) * (float) p);
        if (lane == 0) {
            const float val = __ldg(approx_logits + v) + acc;
            col[v] = val;
            if (val > wmax) wmax = val;
            if (stochastic && val > cmax) cmax = val;
        }
    }
    if (stochastic && lane == 0 && cmax > ninf) emit_hist_bin(cmax, ws->hist[0]);
    if (lane == 0) swmax[warp] = wmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = swmax[0];
#pragma unroll
        for (int w = 1; w < 8; ++w)
            if (swmax[w] > bm) bm = swmax[w];
        ws->bmax[0][blockIdx.x] = bm;
        __threadfence();
        last = atomicInc(&ws->done, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    finalize_screen_thr(ws, 1, stochastic, warp, lane);
}

__global__ void __launch_bounds__(256)
k_markov_screen_q8_0_solo(const uint8_t* __restrict__ w2_q8, const Q81Block* __restrict__ w1_q8,
                          const float* __restrict__ approx_logits, int n_vocab, bool aligned4, bool stochastic,
                          float* __restrict__ col, ScreenWs* __restrict__ ws) {
    markov_screen_q8_0_solo_dev(w2_q8, w1_q8, approx_logits, n_vocab, aligned4, stochastic, col, ws);
}

__device__ __forceinline__ void markov_screen_q8_0_batch_dev(const uint8_t* __restrict__ w2_q8,
                                                             const Q81Block* __restrict__ w1_q8,
                                                             const float* __restrict__ approx_logits, int n_vocab,
                                                             int n_slots, int slot_logit_rows, int step_i,
                                                             bool stochastic, float* __restrict__ col_batch,
                                                             ScreenWs* __restrict__ ws) {
    constexpr int kUnroll = 2;
    __shared__ int s_xq[kDsparkMaxBatchSlots][8][8];
    __shared__ float s_xd[kDsparkMaxBatchSlots][8];
    __shared__ float swmax[kDsparkMaxBatchSlots][8];
    __shared__ bool last;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int idx = tid; idx < n_slots * 64; idx += 256) {
        const int s = idx >> 6, b = (idx >> 3) & 7, j = idx & 7;
        s_xq[s][b][j] = reinterpret_cast<const int*>(w1_q8[(size_t) s * 8 + b].qs)[j];
        if (j == 0) s_xd[s][b] = __low2float(w1_q8[(size_t) s * 8 + b].ds);
    }
    __syncthreads();

    const int blk = lane >> 2, sub = lane & 3;
    const int blk_off = blk * 34, q_off = blk_off + 2 + sub * 8;
    const int warp_id = (int) blockIdx.x * 8 + warp;
    const int total_warps = (int) gridDim.x * 8;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    const size_t log_stride = (size_t) slot_logit_rows * n_vocab;
    const int iters_per_warp = max(1, n_vocab / max(1, step_v));
    const int chunks_per_warp = max(1, (kScreenTargetChunks + total_warps - 1) / total_warps);
    const int chunk_iters = max(1, iters_per_warp / chunks_per_warp);

    const float ninf = __int_as_float(0xff800000);
    // Lane s owns slot s's warp maxima in scalar registers (avoids local STACK spills)
    float my_wmax = ninf, my_cmax = ninf;
    int sub_it = 0;

    int v = warp_id * kUnroll;
    for (; v < limit_u; v += step_v) {
#pragma unroll 1
        for (int u = 0; u < kUnroll; ++u) {
            const uint8_t* row = w2_q8 + (size_t) (v + u) * kMarkovQ80RowBytes;
            const float dw = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(row + blk_off))));
            const int w0 = load_b2_ldg(row + q_off), w1 = load_b2_ldg(row + q_off + 4);
            const float* log_p = approx_logits + ((size_t) step_i * n_vocab + v + u);
            float* col_p = col_batch + (v + u);
#pragma unroll 1
            for (int s = 0; s < n_slots; ++s) {
                int p = __dp4a(w0, s_xq[s][blk][2 * sub], 0);
                p = __dp4a(w1, s_xq[s][blk][2 * sub + 1], p);
                const float acc = warp_sum((dw * s_xd[s][blk]) * (float) p);
                if (lane == s) {
                    const float val = __ldg(log_p) + acc;
                    *col_p = val;
                    if (val > my_wmax) my_wmax = val;
                    if (stochastic && val > my_cmax) my_cmax = val;
                }
                log_p += log_stride;
                col_p += (size_t) n_vocab;
            }
        }
        if (stochastic && ++sub_it == chunk_iters) {
            if (lane < n_slots) { emit_hist_bin(my_cmax, ws->hist[lane]); my_cmax = ninf; }
            sub_it = 0;
        }
    }
    for (; v < n_vocab; ++v) {
        const uint8_t* row = w2_q8 + (size_t) v * kMarkovQ80RowBytes;
        const float dw = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(row + blk_off))));
        const int w0 = load_b2_ldg(row + q_off), w1 = load_b2_ldg(row + q_off + 4);
        const float* log_p = approx_logits + ((size_t) step_i * n_vocab + v);
        float* col_p = col_batch + v;
#pragma unroll 1
        for (int s = 0; s < n_slots; ++s) {
            int p = __dp4a(w0, s_xq[s][blk][2 * sub], 0);
            p = __dp4a(w1, s_xq[s][blk][2 * sub + 1], p);
            const float acc = warp_sum((dw * s_xd[s][blk]) * (float) p);
            if (lane == s) {
                const float val = __ldg(log_p) + acc;
                *col_p = val;
                if (val > my_wmax) my_wmax = val;
                if (stochastic && val > my_cmax) my_cmax = val;
            }
            log_p += log_stride;
            col_p += (size_t) n_vocab;
        }
    }
    if (lane < n_slots) {
        if (stochastic && my_cmax > ninf) emit_hist_bin(my_cmax, ws->hist[lane]);
        swmax[lane][warp] = my_wmax;
    }
    __syncthreads();
    if (tid < n_slots) {
        float bm = swmax[tid][0];
#pragma unroll
        for (int w = 1; w < 8; ++w)
            if (swmax[tid][w] > bm) bm = swmax[tid][w];
        ws->bmax[tid][blockIdx.x] = bm;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicInc(&ws->done, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    finalize_screen_thr(ws, n_slots, stochastic, warp, lane);
}

__global__ void __launch_bounds__(256)
k_markov_screen_q8_0_batch(const uint8_t* __restrict__ w2_q8, const Q81Block* __restrict__ w1_q8,
                           const float* __restrict__ approx_logits, int n_vocab, int n_slots, int slot_logit_rows,
                           int step_i, bool stochastic, float* __restrict__ col_batch, ScreenWs* __restrict__ ws) {
    markov_screen_q8_0_batch_dev(w2_q8, w1_q8, approx_logits, n_vocab, n_slots, slot_logit_rows, step_i, stochastic,
                                 col_batch, ws);
}

// ---- 3. Deterministic radix-capped candidate selection ----

__device__ __forceinline__ unsigned long long screen_cand_key(float v, int id) {
    const unsigned u = __float_as_uint(v);
    const unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) o << 32) | (unsigned) (0xffffffffu - (unsigned) id);
}

__device__ __forceinline__ void select_candidates_dev(const float* __restrict__ col, int n_vocab, int span, int k_max,
                                                      ScreenWs* __restrict__ ws, int s) {
    __shared__ int s_hist[256];
    __shared__ unsigned long long s_want;
    __shared__ int s_need;
    __shared__ int s_cnt;
    __shared__ bool s_last;

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    const float thr = __ldcg(&ws->thr[s]);
    int32_t* dst = ws->cand_ids[s];

    if (!(thr > ninf)) {
        if (blockIdx.x == 0) {
            const int n = min(k_max, n_vocab);
            for (int i = tid; i < n; i += 256) dst[i] = i;
            if (tid == 0) ws->cand_cnt[s] = max(1, n);
        }
        return;
    }

    const int lo = (int) blockIdx.x * span;
    const int hi = min(n_vocab, lo + span);
    const bool aligned4 = (reinterpret_cast<uintptr_t>(col) & 15u) == 0u;
    for (int base_i = lo; base_i < hi; base_i += 1024) {
        const int q = base_i + tid * 4;
        float vals[4] = {ninf, ninf, ninf, ninf};
        if (aligned4 && q + 3 < hi) {
            const float4 f4 = __ldg(reinterpret_cast<const float4*>(col + q));
            vals[0] = f4.x; vals[1] = f4.y; vals[2] = f4.z; vals[3] = f4.w;
        } else {
#pragma unroll
            for (int u = 0; u < 4; ++u)
                if (q + u < hi) vals[u] = __ldg(col + q + u);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int vid = q + u;
            const float val = vals[u];
            const bool hit = (vid < hi) && (val > ninf) && (val >= thr);
            const unsigned mask = __ballot_sync(0xffffffffu, hit);
            if (mask) {
                int base = 0;
                if (lane == 0) base = (int) atomicAdd(&ws->raw_cnt[s], (unsigned) __popc(mask));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (hit) {
                    const int pos = base + __popc(mask & ((1u << lane) - 1u));
                    if (pos < k_max) dst[pos] = vid;
                    if (pos < kRawCandCap) {
                        ws->raw_ids[s][pos] = vid;
                        ws->raw_vals[s][pos] = val;
                    }
                }
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        s_last = atomicInc(&ws->sel_done[s], gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    const int total = (int) __ldcg(&ws->raw_cnt[s]);
    __syncthreads();
    if (tid == 0) ws->raw_cnt[s] = 0u;

    if (total == 0) {
        if (tid == 0) { dst[0] = 0; ws->cand_cnt[s] = 1; }
        return;
    }
    if (total <= k_max) {
        if (tid == 0) ws->cand_cnt[s] = total;
        return;
    }

    const bool use_raw = total <= kRawCandCap;
    const int scan_n = use_raw ? total : n_vocab;
    if (tid == 0) { s_want = 0ull; s_need = k_max; }
    unsigned long long mask = 0ull;
#pragma unroll 1
    for (int shift = 56; shift >= 0; shift -= 8) {
        s_hist[tid] = 0;
        __syncthreads();
        const unsigned long long want = s_want;
        for (int i = tid; i < scan_n; i += 256) {
            const int vid = use_raw ? __ldcg(&ws->raw_ids[s][i]) : i;
            const float v = use_raw ? __ldcg(&ws->raw_vals[s][i]) : __ldg(col + i);
            if (!use_raw && !(v > ninf && v >= thr)) continue;
            const unsigned long long k = screen_cand_key(v, vid);
            if ((k & mask) == want) atomicAdd(&s_hist[(int) ((k >> shift) & 255u)], 1);
        }
        __syncthreads();
        if (warp == 0) {
            int b[8], sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { b[j] = s_hist[255 - 8 * lane - j]; sum += b[j]; }
            int incl = sum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += u;
            }
            const int need = s_need, excl = incl - sum;
            __syncwarp();
            if (excl < need && incl >= need) {
                int acc = excl, j = 0;
                while (acc + b[j] < need) acc += b[j++];
                s_want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                s_need = need - acc;
            }
        }
        mask |= 255ull << shift;
        __syncthreads();
    }
    const unsigned long long kth = s_want;
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    for (int i = tid; i < scan_n; i += 256) {
        const int vid = use_raw ? __ldcg(&ws->raw_ids[s][i]) : i;
        const float v = use_raw ? __ldcg(&ws->raw_vals[s][i]) : __ldg(col + i);
        if ((use_raw || (v > ninf && v >= thr)) && screen_cand_key(v, vid) >= kth) {
            const int p = atomicAdd(&s_cnt, 1);
            if (p < k_max) dst[p] = vid;
        }
    }
    __syncthreads();
    if (tid == 0) ws->cand_cnt[s] = min(k_max, max(1, s_cnt));
}

__global__ void __launch_bounds__(256)
k_select_candidates(const float* __restrict__ col_batch, int n_vocab, int span, int k_max, ScreenWs* __restrict__ ws) {
    const int s = (int) blockIdx.y;
    select_candidates_dev(col_batch + (size_t) s * n_vocab, n_vocab, span, k_max, ws, s);
}

// ---- 4. Exact BF16 output.weight + exact Q8_0(w2) . FP32(w1) candidate rescoring ----

__device__ __forceinline__ void rescore_bf16_cand_dev(const uint16_t* __restrict__ w_bf16,
                                                      const Q81Block* __restrict__ x_q8_col,
                                                      const uint8_t* __restrict__ w2_q8,
                                                      const float* __restrict__ w1_f32, ScreenWs* __restrict__ ws,
                                                      int s, int r_idx) {
    if (r_idx >= ws->cand_cnt[s]) return;
    const int vid = ws->cand_ids[s][r_idx];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const uint16_t* wr = w_bf16 + (size_t) vid * kNIn;

    const int g0 = warp * 32;
    float acc = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int grp = g0 + it * 8 + (lane >> 2);
        const int sub = lane & 3;
        const uint4 wq = __ldg(reinterpret_cast<const uint4*>(wr + (size_t) grp * 32 + sub * 8));
        const int* xp = reinterpret_cast<const int*>(x_q8_col[grp].qs);
        const int x0 = __ldg(xp + 2 * sub), x1 = __ldg(xp + 2 * sub + 1);
        const float dx = __low2float(x_q8_col[grp].ds);
        const uint32_t ww[4] = {wq.x, wq.y, wq.z, wq.w};
        float p = 0.0f;
        p = fmaf(__uint_as_float(ww[0] << 16), (float) (int8_t) (x0 & 0xff), p);
        p = fmaf(__uint_as_float(ww[0] & 0xffff0000u), (float) (int8_t) ((x0 >> 8) & 0xff), p);
        p = fmaf(__uint_as_float(ww[1] << 16), (float) (int8_t) ((x0 >> 16) & 0xff), p);
        p = fmaf(__uint_as_float(ww[1] & 0xffff0000u), (float) (int8_t) ((x0 >> 24) & 0xff), p);
        p = fmaf(__uint_as_float(ww[2] << 16), (float) (int8_t) (x1 & 0xff), p);
        p = fmaf(__uint_as_float(ww[2] & 0xffff0000u), (float) (int8_t) ((x1 >> 8) & 0xff), p);
        p = fmaf(__uint_as_float(ww[3] << 16), (float) (int8_t) ((x1 >> 16) & 0xff), p);
        p = fmaf(__uint_as_float(ww[3] & 0xffff0000u), (float) (int8_t) ((x1 >> 24) & 0xff), p);
        acc = fmaf(dx, p, acc);
    }
    acc = warp_sum(acc);

    float mbias = 0.0f;
    if (warp == 0) {
        const int blk = lane >> 2, sub = lane & 3;
        const uint8_t* mrow = w2_q8 + (size_t) vid * kMarkovQ80RowBytes + blk * 34;
        const float dw = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(mrow))));
        const int w0 = load_b2_ldg(mrow + 2 + sub * 8), w1 = load_b2_ldg(mrow + 6 + sub * 8);
        const float* fp = w1_f32 + blk * 32 + sub * 8;
        float mp = 0.0f;
        mp = fmaf((float) (int8_t) (w0 & 0xff), __ldg(fp + 0), mp);
        mp = fmaf((float) (int8_t) ((w0 >> 8) & 0xff), __ldg(fp + 1), mp);
        mp = fmaf((float) (int8_t) ((w0 >> 16) & 0xff), __ldg(fp + 2), mp);
        mp = fmaf((float) (int8_t) ((w0 >> 24) & 0xff), __ldg(fp + 3), mp);
        mp = fmaf((float) (int8_t) (w1 & 0xff), __ldg(fp + 4), mp);
        mp = fmaf((float) (int8_t) ((w1 >> 8) & 0xff), __ldg(fp + 5), mp);
        mp = fmaf((float) (int8_t) ((w1 >> 16) & 0xff), __ldg(fp + 6), mp);
        mp = fmaf((float) (int8_t) ((w1 >> 24) & 0xff), __ldg(fp + 7), mp);
        mbias = warp_sum(dw * mp);
    }
    __shared__ float sm[5];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) ws->cand_scores[s][r_idx] = (sm[0] + sm[1] + sm[2] + sm[3] + sm[4]) + mbias;
}

__global__ void __launch_bounds__(160)
k_rescore_bf16_cand(const uint16_t* __restrict__ w_bf16, const Q81Block* __restrict__ x_q8,
                    const uint8_t* __restrict__ w2_q8, const float* __restrict__ w1_f32, int slot_logit_rows,
                    int step_i, ScreenWs* __restrict__ ws) {
    const int r_idx = (int) blockIdx.x, s = (int) blockIdx.y;
    const Q81Block* x_col = x_q8 + ((size_t) s * slot_logit_rows + step_i) * kXBlk;
    rescore_bf16_cand_dev(w_bf16, x_col, w2_q8, w1_f32 + (size_t) s * kMarkovRank, ws, s, r_idx);
}

// ---- 5. Candidate greedy pick & stochastic Philox draw ----

__device__ __forceinline__ void cand_pick_greedy_dev(const ScreenWs* __restrict__ ws, int s,
                                                     int32_t* __restrict__ tok_batch, int tok_stride, int step_i) {
    const int lane = (int) (threadIdx.x & 31);
    const int cnt = ws->cand_cnt[s];
    float bv = __int_as_float(0xff800000);
    int bi = 0x7fffffff;
    for (int i = lane; i < cnt; i += 32) {
        const float v = ws->cand_scores[s][i];
        const int id = ws->cand_ids[s][i];
        if (score_better(v, id, bv, bi)) { bv = v; bi = id; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (score_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) tok_batch[(size_t) s * tok_stride + step_i + 1] = bi == 0x7fffffff ? 0 : bi;
}

__global__ void __launch_bounds__(32)
k_cand_pick_greedy(const ScreenWs* __restrict__ ws, int32_t* __restrict__ tok_batch, int tok_stride, int step_i) {
    cand_pick_greedy_dev(ws, (int) blockIdx.x, tok_batch, tok_stride, step_i);
}

__device__ __forceinline__ void cand_sample_dev(const ScreenWs* __restrict__ ws, int s, int n_vocab,
                                                const DsparkDrawMeta* __restrict__ meta, int step_i,
                                                int32_t* __restrict__ pick_out, int32_t* __restrict__ q_ids_out,
                                                float* __restrict__ q_p_out) {
    const DsparkDrawMeta m = *meta;
    int k = (m.top_k > 0 && m.top_k < kDsparkQMax) ? (int) m.top_k : kDsparkQMax;
    if (k > n_vocab) k = n_vocab;
    if (k < 1) k = 1;

    const int tid = (int) threadIdx.x;
    const int cnt = ws->cand_cnt[s];
    const float ninf = __int_as_float(0xff800000);

    __shared__ int32_t sel_ids[kDsparkScreenMaxCandStoch];
    __shared__ float sel_logit[kDsparkScreenMaxCandStoch];
    __shared__ double ex[kDsparkQMax];

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int idx = tid + 256 * j;
        if (idx < cnt) { sel_logit[idx] = ws->cand_scores[s][idx]; sel_ids[idx] = ws->cand_ids[s][idx]; }
        else { sel_logit[idx] = ninf; sel_ids[idx] = n_vocab; }
    }
    __syncthreads();

#pragma unroll 1
    for (int size = 2; size <= kDsparkScreenMaxCandStoch; size <<= 1) {
#pragma unroll 1
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int pos = 2 * tid - (tid & (stride - 1));
            const int partner = pos ^ stride;
            const bool want_first = (pos & size) == 0;
            const float va = sel_logit[pos], vb = sel_logit[partner];
            const int ia = sel_ids[pos], ib = sel_ids[partner];
            if (want_first ? score_better(vb, ib, va, ia) : score_better(va, ia, vb, ib)) {
                sel_logit[pos] = vb; sel_ids[pos] = ib;
                sel_logit[partner] = va; sel_ids[partner] = ia;
            }
            __syncthreads();
        }
    }

    if (tid >= 32) return;
    const int lane = tid;
    int n_valid = 0;
    for (int i = 0; i < k; ++i) {
        if (sel_ids[i] < n_vocab && sel_logit[i] > ninf) ++n_valid;
        else break;
    }
    if (n_valid == 0) {
        if (lane == 0) { sel_ids[0] = 0; sel_logit[0] = 0.0f; }
        n_valid = 1;
    }
    __syncwarp();

    if (!(m.temperature > 0.0f)) {
        for (int i = lane; i < kDsparkQMax; i += 32) {
            q_ids_out[i] = i == 0 ? sel_ids[0] : -1;
            q_p_out[i] = i == 0 ? 1.0f : 0.0f;
        }
        if (lane == 0) *pick_out = sel_ids[0];
        return;
    }

    int n_keep = n_valid;
    const float mx = sel_logit[0];
    if (m.top_p < 1.0f && n_keep > 1) {
        for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) sel_logit[i] - (double) mx);
        __syncwarp();
        double sum = 0.0;
        if (lane == 0) for (int i = 0; i < n_keep; ++i) sum += ex[i];
        sum = __shfl_sync(0xffffffffu, sum, 0);
        __syncwarp();
        for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
        __syncwarp();
        int cut = n_keep;
        if (lane == 0) {
            double cum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if (cum >= (double) m.top_p) { cut = i + 1; break; }
            }
        }
        cut = __shfl_sync(0xffffffffu, cut, 0);
        const int mk = m.min_keep > 1 ? (int) m.min_keep : 1;
        if (cut < mk) cut = mk < n_keep ? mk : n_keep;
        if (cut < n_keep) n_keep = cut;
        __syncwarp();
    }
    if (m.min_p > 0.0f && n_keep > 1) {
        const float thresh = mx + logf(m.min_p);
        for (int i = 1; i < n_keep; ++i)
            if (sel_logit[i] < thresh) { n_keep = i; break; }
    }
    const float inv_t = 1.0f / m.temperature;
    if (inv_t != 1.0f) {
        for (int i = lane; i < n_keep; i += 32) sel_logit[i] *= inv_t;
        __syncwarp();
    }
    const float smx = sel_logit[0];
    for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) sel_logit[i] - (double) smx);
    __syncwarp();
    double sum = 0.0;
    if (lane == 0) for (int i = 0; i < n_keep; ++i) sum += ex[i];
    sum = __shfl_sync(0xffffffffu, sum, 0);
    __syncwarp();
    for (int i = lane; i < n_keep; i += 32) ex[i] = sum > 0.0 ? ex[i] / sum : (i == 0 ? 1.0 : 0.0);
    __syncwarp();

    for (int i = lane; i < kDsparkQMax; i += 32) {
        q_ids_out[i] = i < n_keep ? sel_ids[i] : -1;
        q_p_out[i] = i < n_keep ? (float) ex[i] : 0.0f;
    }
    if (lane == 0) {
        const float u = basalt::kernels::philox_uniform(m.seed, (uint64_t) (m.pos + 1 + step_i),
                                                        basalt::kernels::kPhiloxDraft);
        double cum = 0.0;
        int pi = n_keep - 1;
        for (int i = 0; i < n_keep; ++i) {
            cum += ex[i];
            if ((double) u < cum) { pi = i; break; }
        }
        *pick_out = sel_ids[pi];
    }
}

__global__ void __launch_bounds__(256)
k_cand_sample(const ScreenWs* __restrict__ ws, int n_vocab, const DsparkDrawMeta* __restrict__ meta_batch, int step_i,
              int32_t* __restrict__ tok_batch, int tok_stride, int q_rows_per_slot, int32_t* __restrict__ q_ids_batch,
              float* __restrict__ q_p_batch) {
    const int s = (int) blockIdx.x;
    const size_t q_off = ((size_t) s * q_rows_per_slot + step_i) * kDsparkQMax;
    cand_sample_dev(ws, s, n_vocab, meta_batch + s, step_i, tok_batch + (size_t) s * tok_stride + step_i + 1,
                    q_ids_batch + q_off, q_p_batch + q_off);
}

int stream_device(cudaStream_t stream) {
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        // cudaStreamGetDevice is disallowed on a capturing stream (even under Relaxed mode) and invalidates the
        // capture; fall through to cudaGetDevice while capturing.
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = -1;
            }
        } else if (ce != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return (dev >= 0 && dev < 64) ? dev : 0;
}

int sm_count_of(cudaStream_t s) {
    static std::atomic<int> sms[64];
    const int dev = stream_device(s);
    int n = sms[dev].load(std::memory_order_acquire);
    if (n == 0) {
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) (void) cudaGetLastError();
        if (n <= 0) n = 1;
        sms[dev].store(n, std::memory_order_release);
    }
    return n;
}

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

size_t dspark_head_screen_workspace_bytes() { return sizeof(ScreenWs); }

size_t dspark_markov_w1_q8_bytes(int n_slots) {
    return (size_t) std::max(n_slots, 1) * (size_t) (kMarkovRank / 32) * sizeof(Q81Block);
}

void dspark_markov_gather_conf(const uint16_t* w1, const float* conf_w_tail, const float* conf_hp,
                               const int32_t* tok_batch, int tok_stride, int step_i, int n_slots, int conf_stride,
                               float* w1_f32, void* w1_q8_1, float* dconf, void* stream) {
    if (n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        throw std::invalid_argument("dspark_markov_gather_conf: n_slots");
    k_markov_gather_conf<<<(unsigned) n_slots, 256, 0, (cudaStream_t) stream>>>(
        w1, conf_w_tail, conf_hp, tok_batch, tok_stride, step_i, conf_stride, w1_f32, static_cast<Q81Block*>(w1_q8_1),
        dconf);
    check_cuda("dspark_markov_gather_conf");
}

void dspark_markov_screen_q8_0(const void* w2_q8_0, const void* w1_q8_1, const float* approx_logits, int n_vocab,
                               int n_slots, int slot_logit_rows, int step_i, bool stochastic, float* col_batch,
                               void* screen_ws, void* stream) {
    if (n_vocab <= 0 || n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        throw std::invalid_argument("dspark_markov_screen_q8_0: shape");
    auto st = (cudaStream_t) stream;
    const int sms = sm_count_of(st);
    const int blocks = std::min(kMaxScreenBlocks, std::max(1, std::min(2 * sms, (n_vocab + 31) / 32)));
    auto* ws = static_cast<ScreenWs*>(screen_ws);
    if (n_slots == 1) {
        const float* row_log = approx_logits + (size_t) step_i * n_vocab;
        const bool aligned4 = (reinterpret_cast<uintptr_t>(row_log) & 15u) == 0u;
        k_markov_screen_q8_0_solo<<<(unsigned) blocks, 256, 0, st>>>(
            static_cast<const uint8_t*>(w2_q8_0), static_cast<const Q81Block*>(w1_q8_1), row_log, n_vocab, aligned4,
            stochastic, col_batch, ws);
    } else {
        k_markov_screen_q8_0_batch<<<(unsigned) blocks, 256, 0, st>>>(
            static_cast<const uint8_t*>(w2_q8_0), static_cast<const Q81Block*>(w1_q8_1), approx_logits, n_vocab,
            n_slots, slot_logit_rows, step_i, stochastic, col_batch, ws);
    }
    check_cuda("dspark_markov_screen_q8_0");
}

void dspark_head_rescore_pick(const void* bf16_w, const void* x_q8_1, const void* w2_q8_0, const float* w1_f32,
                              const float* col_batch, int n_in, int n_vocab, int n_slots, int slot_logit_rows,
                              int step_i, bool stochastic, const DsparkDrawMeta* draw_meta, int32_t* tok_batch,
                              int tok_stride, int q_rows_per_slot, int32_t* q_ids_batch, float* q_p_batch,
                              void* screen_ws, void* stream) {
    if (n_in != kNIn || n_vocab <= 0 || n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        throw std::invalid_argument("dspark_head_rescore_pick: shape");
    auto st = (cudaStream_t) stream;
    auto* ws = static_cast<ScreenWs*>(screen_ws);
    const int k_max = stochastic ? kDsparkScreenMaxCandStoch : kDsparkScreenMaxCandGreedy;

    const int n_sel_blocks = std::min(kMaxSelectBlocks, std::max(1, (n_vocab + 1023) / 1024));
    const int sel_span = ((n_vocab + n_sel_blocks - 1) / n_sel_blocks + 3) & ~3;
    k_select_candidates<<<dim3((unsigned) n_sel_blocks, (unsigned) n_slots), 256, 0, st>>>(col_batch, n_vocab, sel_span,
                                                                                           k_max, ws);
    k_rescore_bf16_cand<<<dim3((unsigned) k_max, (unsigned) n_slots), 160, 0, st>>>(
        static_cast<const uint16_t*>(bf16_w), static_cast<const Q81Block*>(x_q8_1),
        static_cast<const uint8_t*>(w2_q8_0), w1_f32, slot_logit_rows, step_i, ws);
    if (stochastic) {
        k_cand_sample<<<(unsigned) n_slots, 256, 0, st>>>(ws, n_vocab, draw_meta, step_i, tok_batch, tok_stride,
                                                          q_rows_per_slot, q_ids_batch, q_p_batch);
    } else {
        k_cand_pick_greedy<<<(unsigned) n_slots, 32, 0, st>>>(ws, tok_batch, tok_stride, step_i);
    }
    check_cuda("dspark_head_rescore_pick");
}

}  // namespace basalt::models::deepseek41
