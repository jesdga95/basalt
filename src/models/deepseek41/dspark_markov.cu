// src/models/deepseek41/dspark_markov.cu - fused Markov gather, confidence, bias and argmax kernels for the
// DSpark drafter (see dspark_kernels.hpp and dspark_head_1bit.hpp).
#include "models/deepseek41/dspark_head_1bit.hpp"
#include "models/deepseek41/dspark_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kMarkovRank = 256;
constexpr int kMaxMarkovBlocks = 512;

struct FusedMarkovWs {
    float val[kDsparkMaxBatchSlots][kMaxMarkovBlocks];
    int32_t idx[kDsparkMaxBatchSlots][kMaxMarkovBlocks];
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

__device__ __forceinline__ void load_w1_lane(const uint16_t* __restrict__ w1, int32_t tok, int lane, float (&pr)[8]) {
    const uint4 w1q = __ldg(reinterpret_cast<const uint4*>(w1 + (size_t) tok * kMarkovRank + lane * 8));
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
                                                      int warp, int lane, int32_t* __restrict__ dtok_batch,
                                                      int tok_stride, int step_i, FusedMarkovWs* __restrict__ ws,
                                                      bool& last) {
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
    if (lane == 0) dtok_batch[(size_t) s * tok_stride + step_i + 1] = bis == 0x7fffffff ? 0 : bis;
}

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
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

__global__ void __launch_bounds__(256) k_markov_step_greedy(const uint16_t* __restrict__ w1,
                                                            const uint16_t* __restrict__ w2,
                                                            const float* __restrict__ logits,
                                                            const float* __restrict__ conf_w_tail,
                                                            const float* __restrict__ conf_hp_row,
                                                            const int32_t* __restrict__ tok_in, int n_vocab,
                                                            bool aligned4, int32_t* __restrict__ tok_out,
                                                            float* __restrict__ conf_out,
                                                            FusedMarkovWs* __restrict__ ws) {
    constexpr int kUnroll = 4;
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ float red[8];
    __shared__ bool last;

    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int32_t prev_tok = *tok_in;

    if (blockIdx.x == 0 && conf_out) {
        const float pt = bf16f(w1[(size_t) prev_tok * kMarkovRank + threadIdx.x]);
        float cs = conf_hp_row[threadIdx.x] + conf_w_tail[threadIdx.x] * pt;
        cs = block_sum(cs, red);
        if (threadIdx.x == 0) *conf_out = 1.f / (1.f + expf(-cs));
    }

    float pr[8];
    load_w1_lane(w1, prev_tok, lane, pr);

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
    if (lane == 0) *tok_out = bi == 0x7fffffff ? 0 : bi;
}

// Register-accumulated batched fused Markov + conf + argmax for small slot counts (NSLOTS in 2..4).
template <int NSLOTS>
__global__ void __launch_bounds__(256) k_markov_step_greedy_batch_reg(
    const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2, const float* __restrict__ logits,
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
    for (int s = 0; s < NSLOTS; ++s) {
        const int32_t tok = dtok_batch[(size_t) s * tok_stride + step_i];
        sp[s][threadIdx.x] = bf16f(w1[(size_t) tok * kMarkovRank + threadIdx.x]);
    }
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
    finalize_batch_argmax(sv, si, NSLOTS, warp, lane, dtok_batch, tok_stride, step_i, ws, last);
}

// Lane-owned batched fused Markov + conf + argmax for n_slots in 5..8 (also handles 1..8): lane s holds (my_bv, my_bi)
// for slot s, keeping register usage low and loading all slots' logits in parallel.
__global__ void __launch_bounds__(256) k_markov_step_greedy_batch_lane(
    const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2, const float* __restrict__ logits,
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
    for (int s = 0; s < n_slots; ++s) {
        const int32_t tok = dtok_batch[(size_t) s * tok_stride + step_i];
        sp[s][threadIdx.x] = bf16f(w1[(size_t) tok * kMarkovRank + threadIdx.x]);
    }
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
    finalize_batch_argmax(sv, si, n_slots, warp, lane, dtok_batch, tok_stride, step_i, ws, last);
}

// Fused gather + confidence + Markov bias writing `col` for stochastic sampling (solo).
__global__ void __launch_bounds__(256) k_markov_bias_conf(const uint16_t* __restrict__ w1,
                                                          const uint16_t* __restrict__ w2,
                                                          const float* __restrict__ logits,
                                                          const float* __restrict__ conf_w_tail,
                                                          const float* __restrict__ conf_hp_row,
                                                          const int32_t* __restrict__ tok_in, int n_vocab,
                                                          bool aligned4, float* __restrict__ col,
                                                          float* __restrict__ conf_out) {
    constexpr int kUnroll = 4;
    __shared__ float red[8];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int32_t prev_tok = *tok_in;

    if (blockIdx.x == 0 && conf_out) {
        const float pt = bf16f(w1[(size_t) prev_tok * kMarkovRank + threadIdx.x]);
        float cs = conf_hp_row[threadIdx.x] + conf_w_tail[threadIdx.x] * pt;
        cs = block_sum(cs, red);
        if (threadIdx.x == 0) *conf_out = 1.f / (1.f + expf(-cs));
    }

    float pr[8];
    load_w1_lane(w1, prev_tok, lane, pr);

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

// Fused gather + confidence + Markov bias writing `col_batch` for stochastic sampling (batched).
__global__ void __launch_bounds__(256) k_markov_bias_conf_batch(
    const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2, const float* __restrict__ logits,
    const float* __restrict__ conf_w_tail, const float* __restrict__ conf_hp, const int32_t* __restrict__ dtok_batch,
    int tok_stride, int step_i, int n_vocab, int n_slots, int slot_logit_rows, int conf_stride,
    float* __restrict__ col_batch, float* __restrict__ dconf_batch) {
    constexpr int kUnroll = 2;
    __shared__ float sp[kDsparkMaxBatchSlots][kMarkovRank];
    __shared__ float red[8];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);

    for (int s = 0; s < n_slots; ++s) {
        const int32_t tok = dtok_batch[(size_t) s * tok_stride + step_i];
        sp[s][threadIdx.x] = bf16f(w1[(size_t) tok * kMarkovRank + threadIdx.x]);
    }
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
            float wv[8];
            unpack_bf16_u4(qs[u], wv);
            const float* log_p = logits + ((size_t) step_i * n_vocab + v + u);
            float* col_p = col_batch + (v + u);
            for (int s = 0; s < n_slots; ++s) {
                float acc = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc += wv[2 * j] * sp[s][lane * 8 + 2 * j];
                    acc += wv[2 * j + 1] * sp[s][lane * 8 + 2 * j + 1];
                }
                acc = warp_sum(acc);
                if (lane == 0) *col_p = __ldg(log_p) + acc;
                log_p += log_stride;
                col_p += (size_t) n_vocab;
            }
        }
    }
    for (; v < n_vocab; ++v) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) v * kMarkovRank + lane * 8));
        float wv[8];
        unpack_bf16_u4(q, wv);
        const float* log_p = logits + ((size_t) step_i * n_vocab + v);
        float* col_p = col_batch + v;
        for (int s = 0; s < n_slots; ++s) {
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc += wv[2 * j] * sp[s][lane * 8 + 2 * j];
                acc += wv[2 * j + 1] * sp[s][lane * 8 + 2 * j + 1];
            }
            acc = warp_sum(acc);
            if (lane == 0) *col_p = __ldg(log_p) + acc;
            log_p += log_stride;
            col_p += (size_t) n_vocab;
        }
    }
}

constexpr int kMarkovQ80RowBytes = (kMarkovRank / 32) * 34;

struct Q81BlockM {
    __half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ int load_b2_ldg(const void* p) {
    const uint16_t* u = static_cast<const uint16_t*>(p);
    return (int) __ldg(u) | ((int) __ldg(u + 1) << 16);
}

__device__ __forceinline__ void markov_step_greedy_q8_0_solo_dev(const uint8_t* __restrict__ w2_q8,
                                                                 const Q81BlockM* __restrict__ w1_q8,
                                                                 const float* __restrict__ logits, int n_vocab,
                                                                 bool aligned4, int32_t* __restrict__ tok_out,
                                                                 FusedMarkovWs* __restrict__ ws) {
    constexpr int kUnroll = 4;
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ bool last;

    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blk = lane >> 2, sub = lane & 3;
    const int* xp = reinterpret_cast<const int*>(w1_q8[blk].qs);
    const int xq0 = __ldg(xp + 2 * sub);
    const int xq1 = __ldg(xp + 2 * sub + 1);
    const float xd = __low2float(w1_q8[blk].ds);
    const int blk_off = blk * 34, q_off = blk_off + 2 + sub * 8;

    const int warp_id = (int) blockIdx.x * 8 + warp;
    const int total_warps = (int) gridDim.x * 8;
    float bv = -INFINITY;
    int bi = 0x7fffffff;

    int v = warp_id * kUnroll;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    for (; v < limit_u; v += step_v) {
        float lv[kUnroll];
        if (lane == 0) {
            if (aligned4) {
                const float4 f4 = __ldg(reinterpret_cast<const float4*>(logits + v));
                lv[0] = f4.x; lv[1] = f4.y; lv[2] = f4.z; lv[3] = f4.w;
            } else {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) lv[u] = __ldg(logits + v + u);
            }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const uint8_t* row = w2_q8 + (size_t) (v + u) * kMarkovQ80RowBytes;
            const uint16_t db = __ldg(reinterpret_cast<const uint16_t*>(row + blk_off));
            int p = __dp4a(load_b2_ldg(row + q_off), xq0, 0);
            p = __dp4a(load_b2_ldg(row + q_off + 4), xq1, p);
            const float s = warp_sum((__half2float(__ushort_as_half(db)) * xd) * (float) p);
            if (lane == 0) {
                const float val = lv[u] + s;
                if (argmax_better(val, v + u, bv, bi)) bv = val, bi = v + u;
            }
        }
    }
    for (; v < n_vocab; ++v) {
        const uint8_t* row = w2_q8 + (size_t) v * kMarkovQ80RowBytes;
        const uint16_t db = __ldg(reinterpret_cast<const uint16_t*>(row + blk_off));
        int p = __dp4a(load_b2_ldg(row + q_off), xq0, 0);
        p = __dp4a(load_b2_ldg(row + q_off + 4), xq1, p);
        const float s = warp_sum((__half2float(__ushort_as_half(db)) * xd) * (float) p);
        if (lane == 0) {
            const float val = __ldg(logits + v) + s;
            if (argmax_better(val, v, bv, bi)) bv = val, bi = v;
        }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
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
    if (lane == 0) *tok_out = bi == 0x7fffffff ? 0 : bi;
}

__global__ void __launch_bounds__(256)
k_markov_step_greedy_q8_0_solo(const uint8_t* __restrict__ w2_q8, const Q81BlockM* __restrict__ w1_q8,
                               const float* __restrict__ logits, int n_vocab, bool aligned4,
                               int32_t* __restrict__ tok_out, FusedMarkovWs* __restrict__ ws) {
    markov_step_greedy_q8_0_solo_dev(w2_q8, w1_q8, logits, n_vocab, aligned4, tok_out, ws);
}

__device__ __forceinline__ void markov_step_greedy_q8_0_batch_dev(const uint8_t* __restrict__ w2_q8,
                                                                  const Q81BlockM* __restrict__ w1_q8,
                                                                  const float* __restrict__ logits, int32_t* dtok_batch,
                                                                  int tok_stride, int step_i, int n_vocab, int n_slots,
                                                                  int slot_logit_rows, FusedMarkovWs* __restrict__ ws) {
    constexpr int kUnroll = 2;
    __shared__ int s_xq[kDsparkMaxBatchSlots][8][8];
    __shared__ float s_xd[kDsparkMaxBatchSlots][8];
    __shared__ float sv[kDsparkMaxBatchSlots][8];
    __shared__ int32_t si[kDsparkMaxBatchSlots][8];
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
    const size_t log_stride = (size_t) slot_logit_rows * n_vocab;

    float my_bv = -INFINITY;
    int my_bi = 0x7fffffff;
    int v = warp_id * kUnroll;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    for (; v < limit_u; v += step_v) {
#pragma unroll 1
        for (int u = 0; u < kUnroll; ++u) {
            const uint8_t* row = w2_q8 + (size_t) (v + u) * kMarkovQ80RowBytes;
            const float dw = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(row + blk_off))));
            const int w0 = load_b2_ldg(row + q_off), w1 = load_b2_ldg(row + q_off + 4);
            const float* log_p = logits + ((size_t) step_i * n_vocab + v + u);
#pragma unroll 1
            for (int s = 0; s < n_slots; ++s) {
                int p = __dp4a(w0, s_xq[s][blk][2 * sub], 0);
                p = __dp4a(w1, s_xq[s][blk][2 * sub + 1], p);
                const float acc = warp_sum((dw * s_xd[s][blk]) * (float) p);
                if (lane == s) {
                    const float val = __ldg(log_p) + acc;
                    if (argmax_better(val, v + u, my_bv, my_bi)) my_bv = val, my_bi = v + u;
                }
                log_p += log_stride;
            }
        }
    }
    for (; v < n_vocab; ++v) {
        const uint8_t* row = w2_q8 + (size_t) v * kMarkovQ80RowBytes;
        const float dw = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(row + blk_off))));
        const int w0 = load_b2_ldg(row + q_off), w1 = load_b2_ldg(row + q_off + 4);
        const float* log_p = logits + ((size_t) step_i * n_vocab + v);
#pragma unroll 1
        for (int s = 0; s < n_slots; ++s) {
            int p = __dp4a(w0, s_xq[s][blk][2 * sub], 0);
            p = __dp4a(w1, s_xq[s][blk][2 * sub + 1], p);
            const float acc = warp_sum((dw * s_xd[s][blk]) * (float) p);
            if (lane == s) {
                const float val = __ldg(log_p) + acc;
                if (argmax_better(val, v, my_bv, my_bi)) my_bv = val, my_bi = v;
            }
            log_p += log_stride;
        }
    }
    if (lane < n_slots) { sv[lane][warp] = my_bv; si[lane][warp] = my_bi; }
    __syncthreads();
    finalize_batch_argmax(sv, si, n_slots, warp, lane, dtok_batch, tok_stride, step_i, ws, last);
}

__global__ void __launch_bounds__(256)
k_markov_step_greedy_q8_0_batch(const uint8_t* __restrict__ w2_q8, const Q81BlockM* __restrict__ w1_q8,
                                const float* __restrict__ logits, int32_t* dtok_batch, int tok_stride, int step_i,
                                int n_vocab, int n_slots, int slot_logit_rows, FusedMarkovWs* __restrict__ ws) {
    markov_step_greedy_q8_0_batch_dev(w2_q8, w1_q8, logits, dtok_batch, tok_stride, step_i, n_vocab, n_slots,
                                      slot_logit_rows, ws);
}

__device__ __forceinline__ void markov_bias_q8_0_dev(const uint8_t* __restrict__ w2_q8,
                                                     const Q81BlockM* __restrict__ w1_q8,
                                                     const float* __restrict__ logits, int n_vocab, int n_slots,
                                                     int slot_logit_rows, int step_i, float* __restrict__ col_batch) {
    constexpr int kUnroll = 2;
    __shared__ int s_xq[kDsparkMaxBatchSlots][8][8];
    __shared__ float s_xd[kDsparkMaxBatchSlots][8];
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
    const size_t log_stride = (size_t) slot_logit_rows * n_vocab;

    int v = warp_id * kUnroll;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    for (; v < limit_u; v += step_v) {
#pragma unroll 1
        for (int u = 0; u < kUnroll; ++u) {
            const uint8_t* row = w2_q8 + (size_t) (v + u) * kMarkovQ80RowBytes;
            const float dw = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(row + blk_off))));
            const int w0 = load_b2_ldg(row + q_off), w1 = load_b2_ldg(row + q_off + 4);
            const float* log_p = logits + ((size_t) step_i * n_vocab + v + u);
            float* col_p = col_batch + (v + u);
#pragma unroll 1
            for (int s = 0; s < n_slots; ++s) {
                int p = __dp4a(w0, s_xq[s][blk][2 * sub], 0);
                p = __dp4a(w1, s_xq[s][blk][2 * sub + 1], p);
                const float acc = warp_sum((dw * s_xd[s][blk]) * (float) p);
                if (lane == 0) *col_p = __ldg(log_p) + acc;
                log_p += log_stride;
                col_p += (size_t) n_vocab;
            }
        }
    }
    for (; v < n_vocab; ++v) {
        const uint8_t* row = w2_q8 + (size_t) v * kMarkovQ80RowBytes;
        const float dw = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(row + blk_off))));
        const int w0 = load_b2_ldg(row + q_off), w1 = load_b2_ldg(row + q_off + 4);
        const float* log_p = logits + ((size_t) step_i * n_vocab + v);
        float* col_p = col_batch + v;
#pragma unroll 1
        for (int s = 0; s < n_slots; ++s) {
            int p = __dp4a(w0, s_xq[s][blk][2 * sub], 0);
            p = __dp4a(w1, s_xq[s][blk][2 * sub + 1], p);
            const float acc = warp_sum((dw * s_xd[s][blk]) * (float) p);
            if (lane == 0) *col_p = __ldg(log_p) + acc;
            log_p += log_stride;
            col_p += (size_t) n_vocab;
        }
    }
}

__global__ void __launch_bounds__(256)
k_markov_bias_q8_0(const uint8_t* __restrict__ w2_q8, const Q81BlockM* __restrict__ w1_q8,
                   const float* __restrict__ logits, int n_vocab, int n_slots, int slot_logit_rows, int step_i,
                   float* __restrict__ col_batch) {
    markov_bias_q8_0_dev(w2_q8, w1_q8, logits, n_vocab, n_slots, slot_logit_rows, step_i, col_batch);
}

}  // namespace

size_t dspark_markov_workspace_bytes() { return sizeof(FusedMarkovWs); }

void dspark_conf_h(const float* w, const float* hcout, int h_rows_per_slot, int n_steps, int n_hidden, int n_slots,
                   int conf_stride, float* conf_hp, void* stream) {
    if (n_steps <= 0 || n_slots <= 0) return;
    k_conf_h<<<dim3((unsigned) n_steps, (unsigned) n_slots), 256, 0, (cudaStream_t) stream>>>(
        w, hcout, h_rows_per_slot, n_hidden, conf_stride, conf_hp);
    check_cuda("dspark_conf_h");
}

void dspark_markov_step_greedy(const uint16_t* w1, const uint16_t* w2, const float* logits, const float* conf_w_tail,
                               const float* conf_hp_row, const int32_t* tok_in, int n_vocab, int32_t* tok_out,
                               float* conf_out, void* workspace, void* stream) {
    if (n_vocab <= 0) throw std::invalid_argument("dspark_markov_step_greedy: empty vocab");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(1, (n_vocab + 31) / 32));
    const bool aligned4 = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u;
    k_markov_step_greedy<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
        w1, w2, logits, conf_w_tail, conf_hp_row, tok_in, n_vocab, aligned4, tok_out, conf_out,
        static_cast<FusedMarkovWs*>(workspace));
    check_cuda("dspark_markov_step_greedy");
}

void dspark_markov_step_greedy_batch(const uint16_t* w1, const uint16_t* w2, const float* logits,
                                     const float* conf_w_tail, const float* conf_hp, int32_t* dtok_batch,
                                     int tok_stride, int step_i, int n_vocab, int n_slots, int slot_logit_rows,
                                     int conf_stride, float* dconf_batch, void* workspace, void* stream) {
    if (n_vocab <= 0 || n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        throw std::invalid_argument("dspark_markov_step_greedy_batch: shape");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(n_slots, (n_vocab + 31) / 32));
    auto* ws = static_cast<FusedMarkovWs*>(workspace);
    auto st = (cudaStream_t) stream;
    if (n_slots == 2) {
        k_markov_step_greedy_batch_reg<2><<<(unsigned) blocks, 256, 0, st>>>(
            w1, w2, logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, slot_logit_rows,
            conf_stride, dconf_batch, ws);
    } else if (n_slots == 3) {
        k_markov_step_greedy_batch_reg<3><<<(unsigned) blocks, 256, 0, st>>>(
            w1, w2, logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, slot_logit_rows,
            conf_stride, dconf_batch, ws);
    } else if (n_slots == 4) {
        k_markov_step_greedy_batch_reg<4><<<(unsigned) blocks, 256, 0, st>>>(
            w1, w2, logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, slot_logit_rows,
            conf_stride, dconf_batch, ws);
    } else {
        const bool aligned4 = (n_vocab % 4 == 0) && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u);
        k_markov_step_greedy_batch_lane<<<(unsigned) blocks, 256, 0, st>>>(
            w1, w2, logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, n_slots, slot_logit_rows,
            conf_stride, aligned4, dconf_batch, ws);
    }
    check_cuda("dspark_markov_step_greedy_batch");
}

void dspark_markov_bias_conf(const uint16_t* w1, const uint16_t* w2, const float* logits, const float* conf_w_tail,
                             const float* conf_hp_row, const int32_t* tok_in, int n_vocab, float* col, float* conf_out,
                             void* stream) {
    if (n_vocab <= 0) throw std::invalid_argument("dspark_markov_bias_conf: empty vocab");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(1, (n_vocab + 31) / 32));
    const bool aligned4 = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u;
    k_markov_bias_conf<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
        w1, w2, logits, conf_w_tail, conf_hp_row, tok_in, n_vocab, aligned4, col, conf_out);
    check_cuda("dspark_markov_bias_conf");
}

void dspark_markov_bias_conf_batch(const uint16_t* w1, const uint16_t* w2, const float* logits,
                                   const float* conf_w_tail, const float* conf_hp, const int32_t* dtok_batch,
                                   int tok_stride, int step_i, int n_vocab, int n_slots, int slot_logit_rows,
                                   int conf_stride, float* col_batch, float* dconf_batch, void* stream) {
    if (n_vocab <= 0 || n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        throw std::invalid_argument("dspark_markov_bias_conf_batch: shape");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(n_slots, (n_vocab + 31) / 32));
    k_markov_bias_conf_batch<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
        w1, w2, logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, n_slots, slot_logit_rows,
        conf_stride, col_batch, dconf_batch);
    check_cuda("dspark_markov_bias_conf_batch");
}

void dspark_markov_step_greedy_q8_0(const void* w2_q8_0, const void* w1_q8_1, const float* logits, int32_t* tok_batch,
                                    int tok_stride, int step_i, int n_vocab, int n_slots, int slot_logit_rows,
                                    void* markov_ws, void* stream) {
    if (n_vocab <= 0 || n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        throw std::invalid_argument("dspark_markov_step_greedy_q8_0: shape");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(n_slots, (n_vocab + 31) / 32));
    auto* ws = static_cast<FusedMarkovWs*>(markov_ws);
    auto st = (cudaStream_t) stream;
    if (n_slots == 1) {
        const float* row_log = logits + (size_t) step_i * n_vocab;
        const bool aligned4 = (reinterpret_cast<uintptr_t>(row_log) & 15u) == 0u;
        k_markov_step_greedy_q8_0_solo<<<(unsigned) blocks, 256, 0, st>>>(
            static_cast<const uint8_t*>(w2_q8_0), static_cast<const Q81BlockM*>(w1_q8_1), row_log, n_vocab, aligned4,
            tok_batch + step_i + 1, ws);
    } else {
        k_markov_step_greedy_q8_0_batch<<<(unsigned) blocks, 256, 0, st>>>(
            static_cast<const uint8_t*>(w2_q8_0), static_cast<const Q81BlockM*>(w1_q8_1), logits, tok_batch, tok_stride,
            step_i, n_vocab, n_slots, slot_logit_rows, ws);
    }
    check_cuda("dspark_markov_step_greedy_q8_0");
}

void dspark_markov_bias_q8_0(const void* w2_q8_0, const void* w1_q8_1, const float* logits, int n_vocab, int n_slots,
                             int slot_logit_rows, int step_i, float* col_batch, void* stream) {
    if (n_vocab <= 0 || n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        throw std::invalid_argument("dspark_markov_bias_q8_0: shape");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(n_slots, (n_vocab + 31) / 32));
    k_markov_bias_q8_0<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(w2_q8_0), static_cast<const Q81BlockM*>(w1_q8_1), logits, n_vocab, n_slots,
        slot_logit_rows, step_i, col_batch);
    check_cuda("dspark_markov_bias_q8_0");
}

}  // namespace basalt::models::deepseek41
