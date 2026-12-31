// src/models/deepseek41/dspark_markov.cu - fused Markov gather, confidence, bias and argmax kernels for the
// DSpark drafter (see dspark_kernels.hpp).
#include "basalt/throw.hpp"
#include "models/deepseek41/dspark_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kMarkovRank = 256;
constexpr int kMaxMarkovBlocks = 512;

struct FusedMarkovWs {
    float val[kDsparkMaxBatchSlots][kMaxMarkovBlocks];
    int32_t idx[kDsparkMaxBatchSlots][kMaxMarkovBlocks];
    alignas(16) uint16_t w1_row[kDsparkMaxBatchSlots][kMarkovRank];
    unsigned done;
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* scratch) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += scratch[i];
    return t;
}

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__device__ __forceinline__ bool argmax_better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ void stage_w1_row_warp(const uint16_t* __restrict__ w1, int32_t tok, int lane,
                                                  uint16_t* __restrict__ dst) {
    reinterpret_cast<uint4*>(dst)[lane] =
        *reinterpret_cast<const uint4*>(w1 + (size_t) tok * kMarkovRank + lane * 8);
}

__device__ __forceinline__ void load_staged_w1_lane(const uint16_t* __restrict__ row, int lane, float (&pr)[8]) {
    const uint4 w1q = *reinterpret_cast<const uint4*>(row + lane * 8);
    const uint32_t w1w[4] = {w1q.x, w1q.y, w1q.z, w1q.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        pr[2 * j] = __uint_as_float(w1w[j] << 16);
        pr[2 * j + 1] = __uint_as_float(w1w[j] & 0xffff0000u);
    }
}

__device__ __forceinline__ float dot_bf16_u4(const uint4& q, const float (&pr)[8]) {
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s += __uint_as_float(words[j] << 16) * pr[2 * j];
        s += __uint_as_float(words[j] & 0xffff0000u) * pr[2 * j + 1];
    }
    return warp_sum(s);
}

__device__ __forceinline__ float dot_bf16_u4_ptr(const uint4& q, const float* __restrict__ p) {
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s += __uint_as_float(words[j] << 16) * p[2 * j];
        s += __uint_as_float(words[j] & 0xffff0000u) * p[2 * j + 1];
    }
    return warp_sum(s);
}

__device__ __forceinline__ void unpack_bf16_u4(const uint4& q, float (&wv)[8]) {
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wv[2 * j] = __uint_as_float(words[j] << 16);
        wv[2 * j + 1] = __uint_as_float(words[j] & 0xffff0000u);
    }
}

__device__ __forceinline__ void finalize_batch_argmax(const float (&sv)[kDsparkMaxBatchSlots][8],
                                                      const int32_t (&si)[kDsparkMaxBatchSlots][8], int n_slots,
                                                      int warp, int lane, const uint16_t* __restrict__ w1_next,
                                                      int32_t* __restrict__ dtok_batch, int tok_stride, int step_i,
                                                      FusedMarkovWs* __restrict__ ws, bool& last) {
    if (warp < n_slots) {
        const int s = warp;
        float bvs = lane < 8 ? sv[s][lane] : -INFINITY;
        int bis = lane < 8 ? si[s][lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bvs, o);
            const int oi = __shfl_down_sync(0xffffffffu, bis, o);
            if (argmax_better(ov, oi, bvs, bis)) bvs = ov, bis = oi;
        }
        if (lane == 0) {
            ws->val[s][blockIdx.x] = bvs;
            ws->idx[s][blockIdx.x] = bis;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicInc(&ws->done, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last || warp >= n_slots) return;
    __threadfence();
    const int s = warp;
    float bvs = -INFINITY;
    int bis = 0x7fffffff;
    for (int b = lane; b < (int) gridDim.x; b += 32) {
        const float v_b = *(volatile float*) &ws->val[s][b];
        const int i_b = *(volatile int32_t*) &ws->idx[s][b];
        if (argmax_better(v_b, i_b, bvs, bis)) bvs = v_b, bis = i_b;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bvs, o);
        const int oi = __shfl_down_sync(0xffffffffu, bis, o);
        if (argmax_better(ov, oi, bvs, bis)) bvs = ov, bis = oi;
    }
    const int32_t pick = __shfl_sync(0xffffffffu, bis == 0x7fffffff ? 0 : bis, 0);
    if (lane == 0) dtok_batch[(size_t) s * tok_stride + step_i + 1] = pick;
    if (w1_next) stage_w1_row_warp(w1_next, pick, lane, ws->w1_row[s]);
}

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("%s: %s", what, cudaGetErrorString(e));
}

// Precomputes per-lane partial sums of conf_w[0..n_hidden) . hcout[s, i] so the fused Markov kernel completes
// confidence with the exact same floating-point accumulation order as k_conf / k_conf_batch.
__global__ void __launch_bounds__(256) k_conf_h(const float* __restrict__ w, const float* __restrict__ hcout,
                                                int h_rows_per_slot, int n_hidden, int conf_stride,
                                                float* __restrict__ conf_hp) {
    const int i = (int) blockIdx.x, s = (int) blockIdx.y;
    const float* h = hcout + ((size_t) s * h_rows_per_slot + i) * n_hidden;
    float acc = 0.f;
    for (int j = (int) threadIdx.x; j < n_hidden; j += 256) acc += w[j] * h[j];
    conf_hp[((size_t) s * conf_stride + i) * kMarkovRank + threadIdx.x] = acc;
}

__global__ void __launch_bounds__(32) k_markov_stage_w1(const uint16_t* __restrict__ w1,
                                                        const int32_t* __restrict__ dtok, int tok_stride, int step_i,
                                                        FusedMarkovWs* __restrict__ ws) {
    const int s = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const int32_t tok = dtok[(size_t) s * tok_stride + step_i];
    stage_w1_row_warp(w1, tok, lane, ws->w1_row[s]);
}

__global__ void __launch_bounds__(256) k_markov_step_greedy(const uint16_t* __restrict__ w1_next,
                                                            const uint16_t* __restrict__ w2,
                                                            const float* __restrict__ logits,
                                                            const float* __restrict__ conf_w_tail,
                                                            const float* __restrict__ conf_hp_row, int n_vocab,
                                                            bool aligned4, int32_t* __restrict__ tok_out,
                                                            float* __restrict__ conf_out,
                                                            FusedMarkovWs* __restrict__ ws) {
    constexpr int kUnroll = 4;
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ float red[8];
    __shared__ bool last;

    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);

    if (blockIdx.x == 0 && conf_out) {
        const float pt = bf16f(ws->w1_row[0][threadIdx.x]);
        float cs = conf_hp_row[threadIdx.x] + conf_w_tail[threadIdx.x] * pt;
        cs = block_sum(cs, red);
        if (threadIdx.x == 0) *conf_out = 1.f / (1.f + expf(-cs));
    }

    float pr[8];
    load_staged_w1_lane(ws->w1_row[0], lane, pr);

    const int warp_id = (int) blockIdx.x * 8 + warp;
    const int total_warps = (int) gridDim.x * 8;
    float bv = -INFINITY;
    int bi = 0x7fffffff;

    int v = warp_id * kUnroll;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    for (; v < limit_u; v += step_v) {
        uint4 qs[kUnroll];
        float lv[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
            qs[u] = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) (v + u) * kMarkovRank + lane * 8));
        if (lane == 0) {
            if (aligned4) {
                const float4 f4 = __ldg(reinterpret_cast<const float4*>(logits + v));
                lv[0] = f4.x;
                lv[1] = f4.y;
                lv[2] = f4.z;
                lv[3] = f4.w;
            } else {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) lv[u] = __ldg(logits + v + u);
            }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const float s = dot_bf16_u4(qs[u], pr);
            if (lane == 0) {
                const float val = lv[u] + s;
                if (argmax_better(val, v + u, bv, bi)) bv = val, bi = v + u;
            }
        }
    }
    for (; v < n_vocab; ++v) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) v * kMarkovRank + lane * 8));
        const float s = dot_bf16_u4(q, pr);
        if (lane == 0) {
            const float val = __ldg(logits + v) + s;
            if (argmax_better(val, v, bv, bi)) bv = val, bi = v;
        }
    }

    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        bv = lane < 8 ? sv[lane] : -INFINITY;
        bi = lane < 8 ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (lane == 0) {
            ws->val[0][blockIdx.x] = bv;
            ws->idx[0][blockIdx.x] = bi;
            __threadfence();
            last = atomicInc(&ws->done, gridDim.x - 1) == gridDim.x - 1;
        }
    }
    __syncthreads();
    if (!last || warp != 0) return;
    __threadfence();
    bv = -INFINITY;
    bi = 0x7fffffff;
    for (int b = lane; b < (int) gridDim.x; b += 32) {
        const float v_b = *(volatile float*) &ws->val[0][b];
        const int i_b = *(volatile int32_t*) &ws->idx[0][b];
        if (argmax_better(v_b, i_b, bv, bi)) bv = v_b, bi = i_b;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    const int32_t pick = __shfl_sync(0xffffffffu, bi == 0x7fffffff ? 0 : bi, 0);
    if (lane == 0) *tok_out = pick;
    if (w1_next) stage_w1_row_warp(w1_next, pick, lane, ws->w1_row[0]);
}

// Register-accumulated batched fused Markov + conf + argmax for small slot counts (NSLOTS in 2..4).
template <int NSLOTS>
__global__ void __launch_bounds__(256) k_markov_step_greedy_batch_reg(
    const uint16_t* __restrict__ w1_next, const uint16_t* __restrict__ w2, const float* __restrict__ logits,
    const float* __restrict__ conf_w_tail, const float* __restrict__ conf_hp, int32_t* __restrict__ dtok_batch,
    int tok_stride, int step_i, int n_vocab, int slot_logit_rows, int conf_stride, float* __restrict__ dconf_batch,
    FusedMarkovWs* __restrict__ ws) {
    constexpr int kUnroll = 4;
    __shared__ float sp[NSLOTS][kMarkovRank];
    __shared__ float sv[kDsparkMaxBatchSlots][8];
    __shared__ int32_t si[kDsparkMaxBatchSlots][8];
    __shared__ float red[8];
    __shared__ bool last;

    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
#pragma unroll
    for (int s = 0; s < NSLOTS; ++s) sp[s][threadIdx.x] = bf16f(ws->w1_row[s][threadIdx.x]);
    __syncthreads();

    if ((int) blockIdx.x < NSLOTS && dconf_batch) {
        const int s = (int) blockIdx.x;
        const float* chp = conf_hp + ((size_t) s * conf_stride + step_i) * kMarkovRank;
        float cs = chp[threadIdx.x] + conf_w_tail[threadIdx.x] * sp[s][threadIdx.x];
        cs = block_sum(cs, red);
        if (threadIdx.x == 0) dconf_batch[(size_t) s * conf_stride + step_i] = 1.f / (1.f + expf(-cs));
    }

    float bv[NSLOTS];
    int bi[NSLOTS];
#pragma unroll
    for (int s = 0; s < NSLOTS; ++s) {
        bv[s] = -INFINITY;
        bi[s] = 0x7fffffff;
    }

    const int warp_id = (int) blockIdx.x * 8 + warp;
    const int total_warps = (int) gridDim.x * 8;
    const size_t log_stride = (size_t) slot_logit_rows * n_vocab;

    int v = warp_id * kUnroll;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    for (; v < limit_u; v += step_v) {
        uint4 qs[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
            qs[u] = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) (v + u) * kMarkovRank + lane * 8));
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            float wv[8];
            unpack_bf16_u4(qs[u], wv);
            const float* log_p = logits + ((size_t) step_i * n_vocab + v + u);
#pragma unroll
            for (int s = 0; s < NSLOTS; ++s) {
                float acc = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc += wv[2 * j] * sp[s][lane * 8 + 2 * j];
                    acc += wv[2 * j + 1] * sp[s][lane * 8 + 2 * j + 1];
                }
                acc = warp_sum(acc);
                if (lane == 0) {
                    const float val = __ldg(log_p) + acc;
                    if (argmax_better(val, v + u, bv[s], bi[s])) bv[s] = val, bi[s] = v + u;
                }
                log_p += log_stride;
            }
        }
    }
    for (; v < n_vocab; ++v) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) v * kMarkovRank + lane * 8));
        float wv[8];
        unpack_bf16_u4(q, wv);
        const float* log_p = logits + ((size_t) step_i * n_vocab + v);
#pragma unroll
        for (int s = 0; s < NSLOTS; ++s) {
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc += wv[2 * j] * sp[s][lane * 8 + 2 * j];
                acc += wv[2 * j + 1] * sp[s][lane * 8 + 2 * j + 1];
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                const float val = __ldg(log_p) + acc;
                if (argmax_better(val, v, bv[s], bi[s])) bv[s] = val, bi[s] = v;
            }
            log_p += log_stride;
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int s = 0; s < NSLOTS; ++s) {
            sv[s][warp] = bv[s];
            si[s][warp] = bi[s];
        }
    }
    __syncthreads();
    finalize_batch_argmax(sv, si, NSLOTS, warp, lane, w1_next, dtok_batch, tok_stride, step_i, ws, last);
}

// Lane-owned batched fused Markov + conf + argmax for n_slots in 5..8 (also handles 1..8): lane s holds (my_bv, my_bi)
// for slot s, keeping register usage low and loading all slots' logits in parallel.
__global__ void __launch_bounds__(256) k_markov_step_greedy_batch_lane(
    const uint16_t* __restrict__ w1_next, const uint16_t* __restrict__ w2, const float* __restrict__ logits,
    const float* __restrict__ conf_w_tail, const float* __restrict__ conf_hp, int32_t* __restrict__ dtok_batch,
    int tok_stride, int step_i, int n_vocab, int n_slots, int slot_logit_rows, int conf_stride, bool aligned4,
    float* __restrict__ dconf_batch, FusedMarkovWs* __restrict__ ws) {
    constexpr int kUnroll = 4;
    __shared__ float sp[kDsparkMaxBatchSlots][kMarkovRank];
    __shared__ float sv[kDsparkMaxBatchSlots][8];
    __shared__ int32_t si[kDsparkMaxBatchSlots][8];
    __shared__ float red[8];
    __shared__ bool last;

    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    for (int s = 0; s < n_slots; ++s) sp[s][threadIdx.x] = bf16f(ws->w1_row[s][threadIdx.x]);
    __syncthreads();

    if ((int) blockIdx.x < n_slots && dconf_batch) {
        const int s = (int) blockIdx.x;
        const float* chp = conf_hp + ((size_t) s * conf_stride + step_i) * kMarkovRank;
        float cs = chp[threadIdx.x] + conf_w_tail[threadIdx.x] * sp[s][threadIdx.x];
        cs = block_sum(cs, red);
        if (threadIdx.x == 0) dconf_batch[(size_t) s * conf_stride + step_i] = 1.f / (1.f + expf(-cs));
    }

    float my_bv = -INFINITY;
    int my_bi = 0x7fffffff;
    const float* my_log_base =
        lane < n_slots ? (logits + ((size_t) lane * slot_logit_rows + step_i) * n_vocab) : nullptr;

    const int warp_id = (int) blockIdx.x * 8 + warp;
    const int total_warps = (int) gridDim.x * 8;

    int v = warp_id * kUnroll;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    for (; v < limit_u; v += step_v) {
        uint4 qs[kUnroll];
        float lv[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
            qs[u] = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) (v + u) * kMarkovRank + lane * 8));
        if (my_log_base) {
            if (aligned4) {
                const float4 f4 = __ldg(reinterpret_cast<const float4*>(my_log_base + v));
                lv[0] = f4.x;
                lv[1] = f4.y;
                lv[2] = f4.z;
                lv[3] = f4.w;
            } else {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) lv[u] = __ldg(my_log_base + v + u);
            }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            float wv[8];
            unpack_bf16_u4(qs[u], wv);
            for (int s = 0; s < n_slots; ++s) {
                float acc = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc += wv[2 * j] * sp[s][lane * 8 + 2 * j];
                    acc += wv[2 * j + 1] * sp[s][lane * 8 + 2 * j + 1];
                }
                acc = warp_sum(acc);
                if (lane == s) {
                    const float val = lv[u] + acc;
                    if (argmax_better(val, v + u, my_bv, my_bi)) my_bv = val, my_bi = v + u;
                }
            }
        }
    }
    for (; v < n_vocab; ++v) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) v * kMarkovRank + lane * 8));
        const float lv0 = my_log_base ? __ldg(my_log_base + v) : 0.f;
        float wv[8];
        unpack_bf16_u4(q, wv);
        for (int s = 0; s < n_slots; ++s) {
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc += wv[2 * j] * sp[s][lane * 8 + 2 * j];
                acc += wv[2 * j + 1] * sp[s][lane * 8 + 2 * j + 1];
            }
            acc = warp_sum(acc);
            if (lane == s) {
                const float val = lv0 + acc;
                if (argmax_better(val, v, my_bv, my_bi)) my_bv = val, my_bi = v;
            }
        }
    }

    if (lane < n_slots) {
        sv[lane][warp] = my_bv;
        si[lane][warp] = my_bi;
    }
    __syncthreads();
    finalize_batch_argmax(sv, si, n_slots, warp, lane, w1_next, dtok_batch, tok_stride, step_i, ws, last);
}

// Fused confidence + Markov bias writing `col` for stochastic sampling (solo), reading staged `w1` from `ws`.
__global__ void __launch_bounds__(256) k_markov_bias_conf(const uint16_t* __restrict__ w2,
                                                          const float* __restrict__ logits,
                                                          const float* __restrict__ conf_w_tail,
                                                          const float* __restrict__ conf_hp_row, int n_vocab,
                                                          bool aligned4, float* __restrict__ col,
                                                          float* __restrict__ conf_out,
                                                          const FusedMarkovWs* __restrict__ ws) {
    constexpr int kUnroll = 4;
    __shared__ float red[8];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);

    if (blockIdx.x == 0 && conf_out) {
        const float pt = bf16f(ws->w1_row[0][threadIdx.x]);
        float cs = conf_hp_row[threadIdx.x] + conf_w_tail[threadIdx.x] * pt;
        cs = block_sum(cs, red);
        if (threadIdx.x == 0) *conf_out = 1.f / (1.f + expf(-cs));
    }

    float pr[8];
    load_staged_w1_lane(ws->w1_row[0], lane, pr);

    const int warp_id = (int) blockIdx.x * 8 + warp;
    const int total_warps = (int) gridDim.x * 8;
    int v = warp_id * kUnroll;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    for (; v < limit_u; v += step_v) {
        uint4 qs[kUnroll];
        float lv[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
            qs[u] = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) (v + u) * kMarkovRank + lane * 8));
        if (lane == 0) {
            if (aligned4) {
                const float4 f4 = __ldg(reinterpret_cast<const float4*>(logits + v));
                lv[0] = f4.x;
                lv[1] = f4.y;
                lv[2] = f4.z;
                lv[3] = f4.w;
            } else {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) lv[u] = __ldg(logits + v + u);
            }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const float s = dot_bf16_u4(qs[u], pr);
            if (lane == 0) col[v + u] = lv[u] + s;
        }
    }
    for (; v < n_vocab; ++v) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) v * kMarkovRank + lane * 8));
        const float s = dot_bf16_u4(q, pr);
        if (lane == 0) col[v] = __ldg(logits + v) + s;
    }
}

// Fused confidence + Markov bias writing `col_batch` for stochastic sampling (batched), reading staged `w1` from `ws`.
__global__ void __launch_bounds__(256) k_markov_bias_conf_batch(
    const uint16_t* __restrict__ w2, const float* __restrict__ logits, const float* __restrict__ conf_w_tail,
    const float* __restrict__ conf_hp, int step_i, int n_vocab, int n_slots, int slot_logit_rows, int conf_stride,
    float* __restrict__ col_batch, float* __restrict__ dconf_batch, const FusedMarkovWs* __restrict__ ws) {
    constexpr int kUnroll = 2;
    __shared__ float sp[kDsparkMaxBatchSlots][kMarkovRank];
    __shared__ float red[8];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);

    for (int s = 0; s < n_slots; ++s) sp[s][threadIdx.x] = bf16f(ws->w1_row[s][threadIdx.x]);
    __syncthreads();

    if ((int) blockIdx.x < n_slots && dconf_batch) {
        const int s = (int) blockIdx.x;
        const float* chp = conf_hp + ((size_t) s * conf_stride + step_i) * kMarkovRank;
        float cs = chp[threadIdx.x] + conf_w_tail[threadIdx.x] * sp[s][threadIdx.x];
        cs = block_sum(cs, red);
        if (threadIdx.x == 0) dconf_batch[(size_t) s * conf_stride + step_i] = 1.f / (1.f + expf(-cs));
    }

    const int warp_id = (int) blockIdx.x * 8 + warp;
    const int total_warps = (int) gridDim.x * 8;
    const size_t log_stride = (size_t) slot_logit_rows * n_vocab;

    int v = warp_id * kUnroll;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    for (; v < limit_u; v += step_v) {
        uint4 qs[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
            qs[u] = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) (v + u) * kMarkovRank + lane * 8));
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const float* log_p = logits + ((size_t) step_i * n_vocab + v + u);
            float* col_p = col_batch + (v + u);
            for (int s = 0; s < n_slots; ++s) {
                const float acc = dot_bf16_u4_ptr(qs[u], &sp[s][lane * 8]);
                if (lane == 0) *col_p = __ldg(log_p) + acc;
                log_p += log_stride;
                col_p += (size_t) n_vocab;
            }
        }
    }
    for (; v < n_vocab; ++v) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) v * kMarkovRank + lane * 8));
        const float* log_p = logits + ((size_t) step_i * n_vocab + v);
        float* col_p = col_batch + v;
        for (int s = 0; s < n_slots; ++s) {
            const float acc = dot_bf16_u4_ptr(q, &sp[s][lane * 8]);
            if (lane == 0) *col_p = __ldg(log_p) + acc;
            log_p += log_stride;
            col_p += (size_t) n_vocab;
        }
    }
}

}  // namespace

size_t dspark_markov_workspace_bytes() { return sizeof(FusedMarkovWs); }

// lab: the second Markov table as bytes, a scale a row (largest value / 127).
__global__ void __launch_bounds__(256) k_w2_bytes(const uint16_t* __restrict__ w2, int n_vocab, int8_t* __restrict__ q, float* __restrict__ scale) {
    for (int v = (int) blockIdx.x; v < n_vocab; v += (int) gridDim.x) {
        const float x = bf16f(w2[(size_t) v * kMarkovRank + threadIdx.x]);
        __shared__ float top[8];
        const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
        float m = fabsf(x);
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) top[warp] = m;
        __syncthreads();
        m = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) m = fmaxf(m, top[i]);
        const float d = m / 127.f;
        q[(size_t) v * kMarkovRank + threadIdx.x] = (int8_t) (d > 0.f ? __float2int_rn(x / d) : 0);
        if (threadIdx.x == 0) scale[v] = d;
        __syncthreads();
    }
}

// lab: a chain step over the byte table: the token before it as bytes too, the products as integers. Where the chain up to here is right with less than
// the chance `least` (conf0[0..step)) nobody will use its token: nothing is read. Argmax: the best token; else the whole column for the sampler.
template <bool Argmax>
__global__ void __launch_bounds__(256) k_markov_bytes(const uint16_t* __restrict__ w1_next, const int8_t* __restrict__ w2, const float* __restrict__ scale,
                                                      const float* __restrict__ logits, const float* __restrict__ conf_w_tail,
                                                      const float* __restrict__ conf_hp_row, int n_vocab, const float* __restrict__ conf0,
                                                      int step, float least, float* __restrict__ col,
                                                      int32_t* __restrict__ tok_out, float* __restrict__ conf_out, FusedMarkovWs* __restrict__ ws) {
    constexpr int kUnroll = 4;
    __shared__ float red[8], sv[8];
    __shared__ int32_t si[8];
    __shared__ bool last;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    float reach = 1.f;
    for (int i = 0; i < step; ++i) reach *= conf0[i];
    if (reach < least) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            *conf_out = 0.f;
            if (Argmax) *tok_out = 0;
        }
        return;
    }
    const float pt = bf16f(ws->w1_row[0][threadIdx.x]);
    if (blockIdx.x == 0) {
        const float cs = block_sum(conf_hp_row[threadIdx.x] + conf_w_tail[threadIdx.x] * pt, red);
        if (threadIdx.x == 0) *conf_out = 1.f / (1.f + expf(-cs));
    }
    // the row of the token before, eight bytes a lane
    float pr[8], m = 0.f;
    load_staged_w1_lane(ws->w1_row[0], lane, pr);
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(pr[i]));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float dp = m / 127.f;
    int p[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i / 4] |= (dp > 0.f ? __float2int_rn(pr[i] / dp) & 0xff : 0) << (8 * (i % 4));

    float bv = -INFINITY;
    int bi = 0x7fffffff;
    const int total = (int) gridDim.x * 8;
    for (int v = ((int) blockIdx.x * 8 + warp) * kUnroll; v < n_vocab; v += total * kUnroll) {
        int2 q[kUnroll];
        const int n = min(kUnroll, n_vocab - v);
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) q[u] = __ldg(reinterpret_cast<const int2*>(w2 + (size_t) (v + min(u, n - 1)) * kMarkovRank + lane * 8));
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            if (u >= n) break;
            int s = __dp4a(q[u].y, p[1], __dp4a(q[u].x, p[0], 0));
#pragma unroll
            for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane != 0) continue;
            const float val = logits[v + u] + scale[v + u] * dp * (float) s;
            if (!Argmax) col[v + u] = val;
            else if (argmax_better(val, v + u, bv, bi)) bv = val, bi = v + u;
        }
    }
    if constexpr (Argmax) {
        if (lane == 0) sv[warp] = bv, si[warp] = bi;
        __syncthreads();
        if (threadIdx.x == 0) {
            bv = sv[0], bi = si[0];
            for (int i = 1; i < 8; ++i)
                if (argmax_better(sv[i], si[i], bv, bi)) bv = sv[i], bi = si[i];
            ws->val[0][blockIdx.x] = bv;
            ws->idx[0][blockIdx.x] = bi;
            __threadfence();
            last = atomicInc(&ws->done, gridDim.x - 1) == gridDim.x - 1;
        }
        __syncthreads();
        if (!last || warp != 0) return;
        __threadfence();
        bv = -INFINITY, bi = 0x7fffffff;
        for (int b = lane; b < (int) gridDim.x; b += 32) {
            const float v_b = *(volatile float*) &ws->val[0][b];
            const int i_b = *(volatile int32_t*) &ws->idx[0][b];
            if (argmax_better(v_b, i_b, bv, bi)) bv = v_b, bi = i_b;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        bi = __shfl_sync(0xffffffffu, bi == 0x7fffffff ? 0 : bi, 0);
        if (lane == 0) *tok_out = bi;
        if (w1_next != nullptr) stage_w1_row_warp(w1_next, bi, lane, ws->w1_row[0]);
    }
}

void dspark_w2_bytes(const uint16_t* w2, int n_vocab, int8_t* q, float* scale, void* stream) {
    k_w2_bytes<<<1024, 256, 0, (cudaStream_t) stream>>>(w2, n_vocab, q, scale);
    check_cuda("dspark_w2_bytes");
}

void dspark_markov_bytes(const uint16_t* w1_next, const int8_t* w2, const float* scale, const float* logits, const float* conf_w_tail, const float* conf_hp_row,
                         int n_vocab, const float* conf0, int step, float least, float* col, int32_t* tok_out, float* conf_out,
                         void* workspace, void* stream) {
    const int blocks = std::min(kMaxMarkovBlocks, std::max(1, (n_vocab + 31) / 32));
    if (col != nullptr)
        k_markov_bytes<false><<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(w1_next, w2, scale, logits, conf_w_tail, conf_hp_row, n_vocab, conf0,
                                                                                    step, least, col, tok_out, conf_out, static_cast<FusedMarkovWs*>(workspace));
    else
        k_markov_bytes<true><<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(w1_next, w2, scale, logits, conf_w_tail, conf_hp_row, n_vocab, conf0,
                                                                                   step, least, col, tok_out, conf_out, static_cast<FusedMarkovWs*>(workspace));
    check_cuda("dspark_markov_bytes");
}

void dspark_conf_h(const float* w, const float* hcout, int h_rows_per_slot, int n_steps, int n_hidden, int n_slots,
                   int conf_stride, float* conf_hp, void* stream) {
    if (n_steps <= 0 || n_slots <= 0) return;
    k_conf_h<<<dim3((unsigned) n_steps, (unsigned) n_slots), 256, 0, (cudaStream_t) stream>>>(
        w, hcout, h_rows_per_slot, n_hidden, conf_stride, conf_hp);
    check_cuda("dspark_conf_h");
}

void dspark_markov_stage_w1(const uint16_t* w1, const int32_t* dtok, int tok_stride, int step_i, int n_slots,
                            void* workspace, void* stream) {
    if (n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        basalt::throw_invalid("dspark_markov_stage_w1: n_slots");
    k_markov_stage_w1<<<(unsigned) n_slots, 32, 0, (cudaStream_t) stream>>>(
        w1, dtok, tok_stride, step_i, static_cast<FusedMarkovWs*>(workspace));
    check_cuda("dspark_markov_stage_w1");
}

void dspark_markov_step_greedy(const uint16_t* w1_next, const uint16_t* w2, const float* logits,
                               const float* conf_w_tail, const float* conf_hp_row, int n_vocab, int32_t* tok_out,
                               float* conf_out, void* workspace, void* stream) {
    if (n_vocab <= 0) basalt::throw_invalid("dspark_markov_step_greedy: empty vocab");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(1, (n_vocab + 31) / 32));
    const bool aligned4 = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u;
    k_markov_step_greedy<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
        w1_next, w2, logits, conf_w_tail, conf_hp_row, n_vocab, aligned4, tok_out, conf_out,
        static_cast<FusedMarkovWs*>(workspace));
    check_cuda("dspark_markov_step_greedy");
}

void dspark_markov_step_greedy_batch(const uint16_t* w1_next, const uint16_t* w2, const float* logits,
                                     const float* conf_w_tail, const float* conf_hp, int32_t* dtok_batch,
                                     int tok_stride, int step_i, int n_vocab, int n_slots, int slot_logit_rows,
                                     int conf_stride, float* dconf_batch, void* workspace, void* stream) {
    if (n_vocab <= 0 || n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        basalt::throw_invalid("dspark_markov_step_greedy_batch: shape");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(n_slots, (n_vocab + 31) / 32));
    auto* ws = static_cast<FusedMarkovWs*>(workspace);
    auto st = (cudaStream_t) stream;
    if (n_slots == 2) {
        k_markov_step_greedy_batch_reg<2><<<(unsigned) blocks, 256, 0, st>>>(
            w1_next, w2, logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, slot_logit_rows,
            conf_stride, dconf_batch, ws);
    } else if (n_slots == 3) {
        k_markov_step_greedy_batch_reg<3><<<(unsigned) blocks, 256, 0, st>>>(
            w1_next, w2, logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, slot_logit_rows,
            conf_stride, dconf_batch, ws);
    } else if (n_slots == 4) {
        k_markov_step_greedy_batch_reg<4><<<(unsigned) blocks, 256, 0, st>>>(
            w1_next, w2, logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, slot_logit_rows,
            conf_stride, dconf_batch, ws);
    } else {
        const bool aligned4 = (n_vocab % 4 == 0) && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u);
        k_markov_step_greedy_batch_lane<<<(unsigned) blocks, 256, 0, st>>>(
            w1_next, w2, logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, n_slots,
            slot_logit_rows, conf_stride, aligned4, dconf_batch, ws);
    }
    check_cuda("dspark_markov_step_greedy_batch");
}

void dspark_markov_bias_conf(const uint16_t* w2, const float* logits, const float* conf_w_tail,
                             const float* conf_hp_row, int n_vocab, float* col, float* conf_out,
                             const void* workspace, void* stream) {
    if (n_vocab <= 0) basalt::throw_invalid("dspark_markov_bias_conf: empty vocab");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(1, (n_vocab + 31) / 32));
    const bool aligned4 = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u;
    k_markov_bias_conf<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
        w2, logits, conf_w_tail, conf_hp_row, n_vocab, aligned4, col, conf_out,
        static_cast<const FusedMarkovWs*>(workspace));
    check_cuda("dspark_markov_bias_conf");
}

void dspark_markov_bias_conf_batch(const uint16_t* w2, const float* logits, const float* conf_w_tail,
                                   const float* conf_hp, int step_i, int n_vocab, int n_slots, int slot_logit_rows,
                                   int conf_stride, float* col_batch, float* dconf_batch, const void* workspace,
                                   void* stream) {
    if (n_vocab <= 0 || n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        basalt::throw_invalid("dspark_markov_bias_conf_batch: shape");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(n_slots, (n_vocab + 31) / 32));
    k_markov_bias_conf_batch<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
        w2, logits, conf_w_tail, conf_hp, step_i, n_vocab, n_slots, slot_logit_rows, conf_stride, col_batch,
        dconf_batch, static_cast<const FusedMarkovWs*>(workspace));
    check_cuda("dspark_markov_bias_conf_batch");
}

}  // namespace basalt::models::deepseek41
