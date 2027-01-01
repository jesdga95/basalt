// src/kernels/cuda/route_good_lossy.cu - see basalt/kernels/route_lossy.hpp.
#include "basalt/kernels/route_lossy.hpp"

#include "basalt/kernels/router_gate.cuh"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kThreads = kRouteGoodLossyRows * kRouteGoodLossyMaxK;   // 512
constexpr int kMaxExpert = 512;
constexpr int kWords = kMaxExpert / 32;                                // an expert a bit
constexpr int32_t kCandTagBase = -0x40000000;                          // marks Stage-1 candidates between two launches
static_assert(kThreads % 32 == 0 && kRouteGoodLossyMaxK <= 32 && kMaxExpert == kThreads);

// A swap candidate: the higher biased score (s + bias) wins, then the higher gate score s, then the lower expert; c < 0 is none.
struct Pick {
    float b, s;
    int c;
};

__device__ __forceinline__ bool better(const Pick& x, const Pick& y) {
    if (x.c < 0) return false;
    if (y.c < 0) return true;
    return x.b > y.b || (x.b == y.b && (x.s > y.s || (x.s == y.s && x.c < y.c)));
}

// Fast 32-token-per-block path when gap == 0 (tail-skip-share only, or counting-only when share == 0).
__global__ void __launch_bounds__(kThreads)
route_good_lossy_share_kernel(const float* __restrict__ logits, ResidentTabs held, int n_tokens, int k, int n_expert,
                              int gate, float share, int32_t* __restrict__ ids, float* __restrict__ weights,
                              int32_t* __restrict__ orig_ids, float* __restrict__ orig_p, unsigned long long* counts) {
    __shared__ int32_t s_id[kThreads];
    __shared__ float s_s[kThreads], s_p[kThreads];
    __shared__ uint8_t s_miss[kThreads], s_cand[kThreads];
    __shared__ float s_den[kRouteGoodLossyRows];
    __shared__ uint32_t s_cpu[kWords];

    const int t0 = (int) blockIdx.x * kRouteGoodLossyRows;
    const int T = min(kRouteGoodLossyRows, n_tokens - t0), n = T * k, tid = (int) threadIdx.x;
    const size_t base = (size_t) t0 * k;
    logits += (size_t) t0 * n_expert;
    if (tid < kWords) s_cpu[tid] = 0u;
    __syncthreads();
    if (tid < n) {
        const int32_t e = ids[base + tid];
        float s = 0.f;
        bool miss = false;
        if (e >= 0 && e < n_expert) {
            const float v = router_gate_score(logits[(size_t) (tid / k) * n_expert + e], gate);
            s = isfinite(v) ? v : 0.f;
            miss = !held.held(e);
        }
        s_id[tid] = e;
        s_s[tid] = s;
        s_miss[tid] = miss;
        s_cand[tid] = 0;
        if (orig_ids != nullptr) orig_ids[base + tid] = e;
    }
    __syncthreads();
    if (tid < T) {   // the token's sum, in slot order
        float d = 0.f;
        for (int j = 0; j < k; ++j) d += s_s[tid * k + j];
        s_den[tid] = isfinite(d) && d > 0.f ? d : 0.f;   // 0: the token is left as it is
    }
    __syncthreads();
    if (tid < n) {
        const float d = s_den[tid / k];
        const float p = d > 0.f ? s_s[tid] / d : 0.f;
        s_p[tid] = p;
        if (orig_p != nullptr) orig_p[base + tid] = p;
    }
    __syncthreads();

    if (share > 0.f && tid < T && s_den[tid] > 0.f) {
        const int b = tid * k;
        float acc = 0.f;
        unsigned taken = 0u;
        for (;;) {
            int lo = -1;
            for (int j = 0; j < k; ++j)
                if (s_miss[b + j] && !(taken >> j & 1u) && (lo < 0 || s_p[b + j] <= s_p[b + lo])) lo = j;
            if (lo < 0 || acc + s_p[b + lo] > share) break;
            acc += s_p[b + lo];
            taken |= 1u << lo;
            s_cand[b + lo] = 1;
        }
    }
    __syncthreads();

    bool drop = false;
    if (share > 0.f) {
        if (tid < n && s_miss[tid] && !s_cand[tid]) atomicOr(&s_cpu[s_id[tid] >> 5], 1u << (s_id[tid] & 31));
        __syncthreads();
        drop = tid < n && s_cand[tid] && !(s_cpu[s_id[tid] >> 5] >> (s_id[tid] & 31) & 1u);
    }
    if (drop) {
        ids[base + tid] = -1;
        weights[base + tid] = 0.f;
    }
    if (counts != nullptr) {
        const int n_miss = __syncthreads_count(tid < n && s_miss[tid]);
        const int n_drop = __syncthreads_count(drop);
        if (tid == 0) {
            atomicAdd(&counts[6], (unsigned long long) n);
            atomicAdd(&counts[7], (unsigned long long) n_miss);
            atomicAdd(&counts[8], (unsigned long long) n_drop);
        }
    }
}

// Per-token Stage 0..2 kernel for gap > 0: one 512-thread block per token so each thread evaluates at most one held
// expert and tokens execute across SMs in parallel. When DeferStage3 is true (share > 0 && n_tokens > 1), Stage-1
// candidates are tagged in `ids` for the window commit kernel below; otherwise Stage 3 and all counts finish here.
template <bool DeferStage3>
__global__ void __launch_bounds__(kThreads)
route_good_lossy_gap_token_kernel(const float* __restrict__ logits, const float* __restrict__ bias, ResidentTabs held,
                                  int k, int n_expert, int gate, float scale, float share, float gap,
                                  int32_t* __restrict__ ids, float* __restrict__ weights, int32_t* __restrict__ orig_ids,
                                  float* __restrict__ orig_p, unsigned long long* counts) {
    __shared__ int32_t s_id[kRouteGoodLossyMaxK];
    __shared__ float s_s[kRouteGoodLossyMaxK], s_b[kRouteGoodLossyMaxK], s_p[kRouteGoodLossyMaxK], s_w[kRouteGoodLossyMaxK];
    __shared__ uint8_t s_miss[kRouteGoodLossyMaxK], s_bok[kRouteGoodLossyMaxK], s_cand[kRouteGoodLossyMaxK], s_swap[kRouteGoodLossyMaxK];
    __shared__ float s_den;
    __shared__ uint32_t s_named[kWords];
    __shared__ float w_b[kThreads / 32], w_s[kThreads / 32];
    __shared__ int32_t w_c[kThreads / 32];

    const int t = (int) blockIdx.x, tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const size_t base = (size_t) t * k;
    const float* tl = logits + (size_t) t * n_expert;

    if (tid < kWords) s_named[tid] = 0u;
    __syncthreads();

    float cand_s = 0.f, cand_b = -INFINITY;
    bool cand_ok = false;
    if (tid < n_expert && held.held(tid)) {
        const float v = router_gate_score(tl[tid], gate);
        const float vb = bias != nullptr ? v + bias[tid] : v;
        if (isfinite(v) && isfinite(vb)) {
            cand_ok = true;
            cand_s = v;
            cand_b = vb;
        }
    }

    if (tid < k) {
        const int32_t e = ids[base + tid];
        float s = 0.f, b = 0.f;
        bool miss = false, b_ok = false;
        if (e >= 0 && e < n_expert) {
            const float v = router_gate_score(tl[e], gate);
            if (isfinite(v)) s = v;
            const float vb = bias != nullptr ? s + bias[e] : s;
            b_ok = isfinite(v) && isfinite(vb);
            if (b_ok) b = vb;
            miss = !held.held(e);
            atomicOr(&s_named[e >> 5], 1u << (e & 31));
        }
        s_id[tid] = e;
        s_s[tid] = s;
        s_b[tid] = b;
        s_bok[tid] = b_ok;
        s_miss[tid] = miss;
        s_cand[tid] = 0;
        s_swap[tid] = 0;
        if (orig_ids != nullptr) orig_ids[base + tid] = e;
    }
    __syncthreads();

    if (tid == 0) {
        float d = 0.f;
        for (int j = 0; j < k; ++j) d += s_s[j];
        const float den = isfinite(d) && d > 0.f ? d : 0.f;
        s_den = den;
        for (int j = 0; j < k; ++j) s_p[j] = den > 0.f ? s_s[j] / den : 0.f;
        if (share > 0.f && den > 0.f) {
            float acc = 0.f;
            unsigned taken = 0u;
            for (;;) {
                int lo = -1;
                for (int j = 0; j < k; ++j)
                    if (s_miss[j] && !(taken >> j & 1u) && (lo < 0 || s_p[j] <= s_p[lo])) lo = j;
                if (lo < 0 || acc + s_p[lo] > share) break;
                acc += s_p[lo];
                taken |= 1u << lo;
                s_cand[lo] = 1;
            }
        }
    }
    __syncthreads();

    if (orig_p != nullptr && tid < k) orig_p[base + tid] = s_p[tid];

    if (s_den > 0.f) {
        for (int j = 0; j < k; ++j) {
            if (!s_miss[j] || s_cand[j] || !s_bok[j]) continue;
            const bool avail = cand_ok && !(s_named[tid >> 5] >> (tid & 31) & 1u);
            Pick best = avail ? Pick{cand_b, cand_s, tid} : Pick{-INFINITY, 0.f, -1};
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const Pick y{__shfl_xor_sync(0xffffffffu, best.b, o), __shfl_xor_sync(0xffffffffu, best.s, o),
                             __shfl_xor_sync(0xffffffffu, best.c, o)};
                if (better(y, best)) best = y;
            }
            if (lane == 0) {
                w_b[warp] = best.b;
                w_s[warp] = best.s;
                w_c[warp] = best.c;
            }
            __syncthreads();
            if (warp == 0) {
                Pick cur = lane < (kThreads / 32) ? Pick{w_b[lane], w_s[lane], w_c[lane]} : Pick{-INFINITY, 0.f, -1};
#pragma unroll
                for (int o = 8; o; o >>= 1) {
                    const Pick y{__shfl_xor_sync(0xffffffffu, cur.b, o), __shfl_xor_sync(0xffffffffu, cur.s, o),
                                 __shfl_xor_sync(0xffffffffu, cur.c, o)};
                    if (better(y, cur)) cur = y;
                }
                if (lane == 0 && cur.c >= 0 && s_b[j] - cur.b <= gap * s_den) {
                    s_id[j] = cur.c;
                    const float ws = cur.s < s_s[j] ? cur.s : s_s[j];
                    s_w[j] = ws / (s_den + 1e-20f) * scale;
                    s_swap[j] = 1;
                    s_named[cur.c >> 5] |= 1u << (cur.c & 31);
                }
            }
            __syncthreads();
        }
    }

    if constexpr (DeferStage3) {
        if (tid < k) {
            if (s_swap[tid]) {
                ids[base + tid] = s_id[tid];
                weights[base + tid] = s_w[tid];
            } else if (s_cand[tid]) {
                ids[base + tid] = kCandTagBase - s_id[tid];
            }
        }
        if (counts != nullptr && warp == 0) {
            const unsigned mask = (1u << k) - 1u;
            const int n_miss = __popc(__ballot_sync(0xffffffffu, tid < k && s_miss[tid]) & mask);
            const int n_swap = __popc(__ballot_sync(0xffffffffu, tid < k && s_swap[tid]) & mask);
            if (tid == 0) {
                atomicAdd(&counts[6], (unsigned long long) k);
                atomicAdd(&counts[7], (unsigned long long) n_miss);
                atomicAdd(&counts[9], (unsigned long long) n_swap);
            }
        }
        return;
    }

    bool drop = false;
    if (share > 0.f) {
        if (tid < kWords) s_named[tid] = 0u;
        __syncthreads();
        if (tid < k && s_miss[tid] && !s_cand[tid] && !s_swap[tid]) atomicOr(&s_named[s_id[tid] >> 5], 1u << (s_id[tid] & 31));
        __syncthreads();
        drop = tid < k && s_cand[tid] && !(s_named[s_id[tid] >> 5] >> (s_id[tid] & 31) & 1u);
    }
    if (tid < k) {
        if (drop) {
            ids[base + tid] = -1;
            weights[base + tid] = 0.f;
        } else if (s_swap[tid]) {
            ids[base + tid] = s_id[tid];
            weights[base + tid] = s_w[tid];
        }
    }
    if (counts != nullptr && warp == 0) {
        const unsigned mask = (1u << k) - 1u;
        const int n_miss = __popc(__ballot_sync(0xffffffffu, tid < k && s_miss[tid]) & mask);
        const int n_drop = __popc(__ballot_sync(0xffffffffu, drop) & mask);
        const int n_swap = __popc(__ballot_sync(0xffffffffu, tid < k && s_swap[tid]) & mask);
        if (tid == 0) {
            atomicAdd(&counts[6], (unsigned long long) k);
            atomicAdd(&counts[7], (unsigned long long) n_miss);
            atomicAdd(&counts[8], (unsigned long long) n_drop);
            atomicAdd(&counts[9], (unsigned long long) n_swap);
        }
    }
}

// Stage-3 window commit when gap > 0, share > 0 and n_tokens > 1: resolves tagged candidates per 32-token chunk.
__global__ void __launch_bounds__(kThreads)
route_good_lossy_commit_kernel(ResidentTabs held, int n_tokens, int k, int n_expert, int32_t* __restrict__ ids,
                               float* __restrict__ weights, unsigned long long* counts) {
    __shared__ uint32_t s_cpu[kWords];
    const int t0 = (int) blockIdx.x * kRouteGoodLossyRows;
    const int T = min(kRouteGoodLossyRows, n_tokens - t0), n = T * k, tid = (int) threadIdx.x;
    const size_t base = (size_t) t0 * k;
    if (tid < kWords) s_cpu[tid] = 0u;
    __syncthreads();
    const int32_t raw = tid < n ? ids[base + tid] : -1;
    const bool cand = tid < n && raw <= kCandTagBase && raw > kCandTagBase - n_expert;
    const int32_t e = cand ? (kCandTagBase - raw) : raw;
    if (tid < n && !cand && e >= 0 && e < n_expert && !held.held(e)) atomicOr(&s_cpu[e >> 5], 1u << (e & 31));
    __syncthreads();
    const bool drop = cand && !(s_cpu[e >> 5] >> (e & 31) & 1u);
    if (cand) {
        if (drop) {
            ids[base + tid] = -1;
            weights[base + tid] = 0.f;
        } else {
            ids[base + tid] = e;
        }
    }
    if (counts != nullptr) {
        const int n_drop = __syncthreads_count(drop);
        if (tid == 0 && n_drop > 0) atomicAdd(&counts[8], (unsigned long long) n_drop);
    }
}

}  // namespace

void route_good_lossy(const float* logits, const float* bias, const ResidentTabs& held, int n_tokens, int k, int n_expert,
                      int gate, float weight_scale, float share, float gap, int32_t* ids, float* weights,
                      int32_t* orig_ids, float* orig_p, unsigned long long* counts, void* stream) {
    if (n_tokens < 1) return;
    if (k < 1 || k > kRouteGoodLossyMaxK || n_expert < 1 || n_expert > kMaxExpert || (gate != 0 && gate != 1)) {
        basalt::log::error("basalt", "route_good_lossy: k %d, %d experts or gate %d is not taken", k, n_expert, gate);
        std::exit(1);
    }
    const auto st = (cudaStream_t) stream;
    const int blocks = (n_tokens + kRouteGoodLossyRows - 1) / kRouteGoodLossyRows;
    if (gap <= 0.f) {
        route_good_lossy_share_kernel<<<blocks, kThreads, 0, st>>>(logits, held, n_tokens, k, n_expert, gate, share, ids,
                                                                   weights, orig_ids, orig_p, counts);
    } else if (share > 0.f && n_tokens > 1) {
        route_good_lossy_gap_token_kernel<true><<<n_tokens, kThreads, 0, st>>>(logits, bias, held, k, n_expert, gate,
                                                                               weight_scale, share, gap, ids, weights,
                                                                               orig_ids, orig_p, counts);
        route_good_lossy_commit_kernel<<<blocks, kThreads, 0, st>>>(held, n_tokens, k, n_expert, ids, weights, counts);
    } else {
        route_good_lossy_gap_token_kernel<false><<<n_tokens, kThreads, 0, st>>>(logits, bias, held, k, n_expert, gate,
                                                                                weight_scale, share, gap, ids, weights,
                                                                                orig_ids, orig_p, counts);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "route_good_lossy: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
