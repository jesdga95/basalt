// src/kernels/cuda/route_tail_skip.cu - see basalt/kernels/route_lossy.hpp.
#include "basalt/kernels/route_lossy.hpp"

#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr uint8_t kTierGpu = 0;
constexpr uint8_t kTierRam = 1;
constexpr uint8_t kTierFile = 2;

// One block, one thread per window entry. Unpacked residency pointers keep all tables in registers (0 stack spill).
__global__ void __launch_bounds__(kRouteTailSkipMax) route_tail_skip_kernel(int32_t* __restrict__ ids, float* __restrict__ w,
                                                                           const int32_t* __restrict__ t0,
                                                                           const int32_t* __restrict__ t1,
                                                                           const int32_t* __restrict__ t2,
                                                                           const int32_t* __restrict__ t3,
                                                                           int n, int k, int R, float ram_cap,
                                                                           float static_single, float static_budget,
                                                                           float ssd_scale, int n_expert,
                                                                           unsigned long long* counts) {
    __shared__ int32_t s_ids[kRouteTailSkipMax];
    __shared__ uint8_t s_tail[kRouteTailSkipMax];
    __shared__ uint8_t s_tier[kRouteTailSkipMax];
    __shared__ uint8_t s_rank[kRouteTailSkipMax];
    const int tid = threadIdx.x;
    bool miss = false;
    int r = 0;
    if (tid < n) {
        const int32_t e = ids[tid];
        s_ids[tid] = e;
        r = route_weight_rank(w, tid, k);
        s_rank[tid] = (uint8_t) r;
        uint8_t tier = kTierGpu;
        if (e >= 0 && e < n_expert) {
            const int32_t v0 = t0 != nullptr ? t0[e] : -1;
            const int32_t v1 = t1 != nullptr ? t1[e] : -1;
            const int32_t v2 = t2 != nullptr ? t2[e] : -1;
            const int32_t v3 = t3 != nullptr ? t3[e] : -1;
            const bool is_held = v0 >= 0 || v1 >= 0 || v2 >= 0 || v3 >= 0;
            miss = !is_held;
            if (miss) {
                const bool on_file = v0 == ResidentTabs::kInFile || v1 == ResidentTabs::kInFile ||
                                     v2 == ResidentTabs::kInFile || v3 == ResidentTabs::kInFile;
                tier = on_file ? kTierFile : kTierRam;
            }
        }
        s_tier[tid] = tier;
        s_tail[tid] = !(ssd_scale > 0.0f) ? (uint8_t) (r >= R) : 0;
    }
    if (ssd_scale > 0.0f) {
        __syncthreads();
        const int base = tid < n ? tid - tid % k : 0;
        float wsum = 0.0f, wtail2 = 0.0f, wr = 0.0f;
        const bool w_ok = tid < n && route_token_weight_sum(w, base, k, n, wsum);
        if (w_ok) {
            for (int j = 0; j < k; ++j) {
                const int rj = s_rank[base + j];
                const float wj = w[base + j];
                if (rj >= R) wtail2 = fmaf(wj, wj, wtail2);
                if (rj == R) wr = wj;
            }
        }
        const float ssd_budget = static_budget * wsum;
        const float file_single = static_single * wsum;
        const float ssd_budget2 = ssd_scale * wtail2;
        const float ssd_single2 = ssd_scale * (wr * wr);
        // Pass 1: SSD misses (rank > 0), lightest first, bounded in linear weight (flat tokens) and L2 energy (peaked tokens).
        if (w_ok && s_tier[tid] == kTierFile && r > 0) {
            const float wi = w[tid];
            if (wi <= file_single && (wi * wi) <= ssd_single2) {
                float cum_ssd = wi, cum_ssd2 = wi * wi;
                for (int j = 0; j < k; ++j) {
                    const int idx = base + j;
                    if (idx != tid && s_tier[idx] == kTierFile) {
                        const float wj = w[idx];
                        if (wj < wi || (wj == wi && idx > tid)) {
                            cum_ssd += wj;
                            cum_ssd2 = fmaf(wj, wj, cum_ssd2);
                        }
                    }
                }
                s_tail[tid] = (cum_ssd <= ssd_budget && cum_ssd2 <= ssd_budget2) ? 1 : 0;
            }
        }
        __syncthreads();
        // Pass 2: RAM misses (rank >= R), lightest first, tightened by (1-f)^2 and backed off after SSD drops.
        if (w_ok && s_tier[tid] == kTierRam && r >= R) {
            const float wi = w[tid];
            if (wi <= ram_cap * wsum) {
                float ssd_used = 0.0f, ssd_used2 = 0.0f;
                float cum_ram = wi, cum_ram2 = wi * wi;
                for (int j = 0; j < k; ++j) {
                    const int idx = base + j;
                    const uint8_t tj = s_tier[idx];
                    const float wj = w[idx];
                    if (tj == kTierFile && s_tail[idx] != 0) {
                        ssd_used += wj;
                        ssd_used2 = fmaf(wj, wj, ssd_used2);
                    } else if (idx != tid && tj == kTierRam && (wj < wi || (wj == wi && idx > tid))) {
                        cum_ram += wj;
                        cum_ram2 = fmaf(wj, wj, cum_ram2);
                    }
                }
                const bool within = (ssd_used + cum_ram) <= ssd_budget && (ssd_used2 + cum_ram2) <= wtail2;
                s_tail[tid] = (!(ssd_used > 0.0f) || within) ? 1 : 0;
            }
        }
    }
    __syncthreads();
    const bool drop = tid < n && route_tail_drop(s_ids, s_tail, n, tid, miss);
    const int n_miss = __syncthreads_count(miss), n_drop = __syncthreads_count(drop);
    if (drop) {
        ids[tid] = -1;
        w[tid] = 0.0f;
    }
    if (counts != nullptr && tid == 0) {
        atomicAdd(&counts[0], (unsigned long long) n);
        atomicAdd(&counts[1], (unsigned long long) n_miss);
        atomicAdd(&counts[2], (unsigned long long) n_drop);
    }
}

// lab: one block, one thread per window entry.
__global__ void __launch_bounds__(kRouteByWeightMax) route_by_weight_kernel(int32_t* __restrict__ ids, float* __restrict__ w, ResidentTabs held, int n, int k, int n_expert,
                                                                            unsigned long long* counts, int32_t* __restrict__ wants) {
    __shared__ int32_t s_ids[kRouteByWeightMax];
    __shared__ uint8_t s_tail[kRouteByWeightMax];
    const int tid = threadIdx.x;
    bool miss = false;
    float sum = 0.f;
    if (tid < n) {
        const int32_t e = ids[tid];
        s_ids[tid] = e;
        const int at = e >= 0 && e < n_expert ? held.where(e) : 0;
        const bool careful = held.live != nullptr && tid / k < 32 && (((uint32_t) held.live[2] >> (tid / k)) & 1u);
        const bool calm = held.ram_calm >= 0.f && held.live != nullptr && held.live[3] == 0;   // LAB_AUTO
        const float from = at == 0 ? 0.f : at == 1 ? (calm ? held.ram_calm : held.wait_ram) : held.live != nullptr ? __int_as_float(held.live[careful ? 1 : 0]) : held.wait;
        for (int j = tid - tid % k, m = j + k; j < m; ++j) sum += w[j];
        s_tail[tid] = w[tid] < from * sum;
        miss = from > 0.f;
        if (held.quick_wait > 0.f && counts != nullptr && at == 2 && w[tid] / (sum + 1e-20f) < held.quick_wait)
            atomicAdd(&counts[7], (unsigned long long) (w[tid] / (sum + 1e-20f) * 1e6f));
        if (wants != nullptr) wants[tid] = at != 0 ? e : -1;
    }
    __syncthreads();
    const bool drop = tid < n && route_tail_drop(s_ids, s_tail, n, tid, miss);
    const int n_miss = __syncthreads_count(miss), n_drop = __syncthreads_count(drop);   // (every thread has its sum by now: the weights may change)
    if (drop) {
        if (counts != nullptr) atomicAdd(&counts[6], (unsigned long long) (w[tid] / (sum + 1e-20f) * 1e6f));
        ids[tid] = -1;
        w[tid] = 0.0f;
    }
    if (counts != nullptr && tid == 0) {
        atomicAdd(&counts[0], (unsigned long long) n);
        atomicAdd(&counts[1], (unsigned long long) n_miss);
        atomicAdd(&counts[2], (unsigned long long) n_drop);
    }
}

// lab: one block a token, one thread an expert.
__global__ void __launch_bounds__(512) route_wants_kernel(const float* __restrict__ logits, const float* __restrict__ bias, ResidentTabs held,
                                                          int n_expert, int k, int32_t* __restrict__ out, bool only_ram) {
    __shared__ float s_b[512];
    const int e = threadIdx.x, t = blockIdx.x;
    float b = -INFINITY;
    if (e < n_expert) {
        const float x = logits[(size_t) t * n_expert + e], sp = x > 20.f ? x : logf(1.f + expf(x));
        b = sqrtf(sp) + (bias != nullptr ? bias[e] : 0.f);
        if (isnan(b)) b = -INFINITY;
    }
    s_b[e] = b;
    __syncthreads();
    if (e >= n_expert) return;
    int rank = 0;
    for (int j = 0; j < n_expert && rank < k; ++j) rank += s_b[j] > b || (s_b[j] == b && j < e);
    if (rank < k) out[t * k + rank] = held.where(e) == 0 || (only_ram && held.where(e) != 1) ? -1 : e;
}

// (a failed launch must not run on with a window half routed)
void launched(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return;
    basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
    std::exit(1);
}

}  // namespace

void route_by_weight(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k, int n_expert, unsigned long long* counts, void* stream, int32_t* wants) {
    if (k < 1 || n_entries < 1 || n_entries > kRouteByWeightMax) return;
    route_by_weight_kernel<<<1, n_entries <= 128 ? 128 : kRouteByWeightMax, 0, (cudaStream_t) stream>>>(ids, weights, held, n_entries, k, n_expert, counts, wants);
    launched("route_by_weight");
}

void route_wants(const float* logits, const float* bias, const ResidentTabs& held, int n_tokens, int n_expert, int k, int32_t* out,
                 void* stream, bool only_ram) {
    if (n_tokens < 1 || n_expert < k || n_expert > 512) return;
    route_wants_kernel<<<n_tokens, (n_expert + 31) / 32 * 32, 0, (cudaStream_t) stream>>>(logits, bias, held, n_expert, k, out, only_ram);
    launched("route_wants");
}

void route_tail_skip(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k, int rank, int n_expert,
                     unsigned long long* counts, void* stream, float file_frac) {
    if (rank < 1 || rank >= k || n_entries < 1 || n_entries > kRouteTailSkipMax || k < 1) return;
    float ram_cap = 0.0f, static_single = 0.0f, static_budget = 0.0f, ssd_scale = 0.0f;
    if (file_frac > 0.0f) route_ssd_tail_params(rank, k, file_frac, ram_cap, static_single, static_budget, ssd_scale);
    const int32_t* const t0 = held.n > 0 ? held.t[0] : nullptr;
    const int32_t* const t1 = held.n > 1 ? held.t[1] : nullptr;
    const int32_t* const t2 = held.n > 2 ? held.t[2] : nullptr;
    const int32_t* const t3 = held.n > 3 ? held.t[3] : nullptr;
    route_tail_skip_kernel<<<1, kRouteTailSkipMax, 0, (cudaStream_t) stream>>>(
        ids, weights, t0, t1, t2, t3, n_entries, k, rank, ram_cap, static_single, static_budget, ssd_scale, n_expert,
        counts);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "route_tail_skip: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
