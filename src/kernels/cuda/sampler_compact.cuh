// src/kernels/cuda/sampler_compact.cuh - filter before sorting for solo windows.
#pragma once
#include "sampler_wide.cuh"
#include "basalt/kernels/sampler_compact.hpp"

namespace basalt::kernels {
namespace {

constexpr int kCompactVocab = 262144;
constexpr int kCompactThreads = 128;
constexpr int kCompactGroups = 512;
constexpr int kCompactCap = 1024;
constexpr int kCompactMaxRows = 128;
static_assert(kCompactGroups * kCompactThreads * 4 == kCompactVocab);
static_assert(kCompactCap == kWideChunks);

struct CompactRow {
    unsigned long long item[kCompactCap];  // sort key, then ascending token id
    unsigned peak[kCompactGroups];
    unsigned cut;
    int n;
};
static_assert(sizeof(CompactRow) <= 3072 * sizeof(float));

template <typename T>
__device__ __forceinline__ T compact_sort(T x, T* shared, int n) {
    // Pad to the next power of two with maximal keys. Every thread participates in
    // all block barriers. Within a warp only the exchanged word travels.
    const int i = threadIdx.x;
    for (int size = 2; size / 2 < n; size *= 2) {
        for (int off = size / 2; off; off >>= 1) {
            T other;
            if (off >= 32) {
                shared[i] = x;
                __syncthreads();
                other = shared[i ^ off];
                __syncthreads();
            } else {
                other = __shfl_xor_sync(kFullMask, x, off);
            }
            const bool low = ((i & size) == 0) == ((i & off) == 0);
            if (low ? other < x : other > x) x = other;
        }
    }
    return x;
}

__device__ __forceinline__ unsigned compact_min(unsigned x) {
#pragma unroll
    for (int d = 16; d; d >>= 1) x = min(x, __shfl_xor_sync(kFullMask, x, d));
    return x;
}

__global__ void __launch_bounds__(kCompactThreads)
compact_peaks(const float* __restrict__ logits, const SamplerParams p, CompactRow* __restrict__ rows) {
    const int b = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const float* l = logits + (size_t) t * kCompactVocab;
    unsigned v = 0xffffffffu;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int id = (b + j * kCompactGroups) * kCompactThreads + i;
        v = min(v, wide_key(masked_logit(l, id, p)));
    }
    v = compact_min(v);
    __shared__ unsigned peak[4];
    if ((i & 31) == 0) peak[i / 32] = v;
    __syncthreads();
    if (i == 0) rows[t].peak[b] = min(min(peak[0], peak[1]), min(peak[2], peak[3]));
}

template <bool bounded, bool nucleus = false>
__global__ void __launch_bounds__(kCompactGroups)
compact_limit(CompactRow* rows, const SamplerParams p) {
    CompactRow& r = rows[blockIdx.x];
    const int i = threadIdx.x;
    __shared__ unsigned tmp[kCompactGroups];
    unsigned v = r.peak[i];
    if constexpr (bounded) {
        // The kth greatest group maximum cannot exceed the kth greatest
        // vocabulary logit. Keep equality so tied ids are decided after sorting.
        v = compact_sort(v, tmp, kCompactGroups);
        if (i == p.top_k - 1) r.cut = v;
        if (i == 0) r.n = isfinite(wide_value(v)) && isfinite(wide_value(v) * (1.f / p.temperature)) ? 0 : -kCompactVocab - 1;
    } else {
        v = compact_min(v);
        if ((i & 31) == 0) tmp[i / 32] = v;
        __syncthreads();
        if (i >= 32) return;
        v = compact_min(i < kCompactGroups / 32 ? tmp[i] : 0xffffffffu);
        if (i == 0) {
            const float peak = wide_value(v);
            const float thresh = nucleus ? peak : peak + logf(p.min_p);
            r.cut = wide_key(thresh);
            r.n = isfinite(peak) && isfinite(thresh) && isfinite(peak * (1.f / p.temperature)) ? 0 : -kCompactVocab - 1;
        }
    }
}

__device__ __forceinline__ void compact_append(CompactRow& r, unsigned k, unsigned cut, int id) {
    const unsigned mask = __ballot_sync(kFullMask, k <= cut && k != 0xff800000u);
    if (!mask) return;
    const int lane = threadIdx.x & 31;
    int base = 0;
    if (!lane) base = atomicAdd(&r.n, __popc(mask));
    base = __shfl_sync(kFullMask, base, 0);
    const unsigned bit = 1u << lane;
    const int at = base + __popc(mask & (bit - 1));
    if ((mask & bit) && (unsigned) at < kCompactCap)
        r.item[at] = ((unsigned long long) k << 32) | (unsigned) id;
}

__global__ void __launch_bounds__(kCompactThreads)
compact_collect(const float* __restrict__ logits, const SamplerParams p, CompactRow* __restrict__ rows) {
    const int b = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    CompactRow& r = rows[t];
    const unsigned cut = r.cut;
    if (r.peak[b] > cut) return;
    const float* l = logits + (size_t) t * kCompactVocab;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int id = (b + j * kCompactGroups) * kCompactThreads + i;
        const unsigned k = wide_key(masked_logit(l, id, p));
        compact_append(r, k, cut, id);
    }
}

// A nucleus cut uses mass from every token, including the tail removed by
// min_p. Compute it in the peak buffer after the peak reduction. Only the
// candidates need sorting. A row with no floor must prove that its prefix
// reached the requested mass or decline to the original wide sampler.
constexpr int kMassGroups = kCompactGroups / 2;
constexpr int kMassThreads = 256;
static_assert(kMassGroups * kMassThreads * 4 == kCompactVocab);
static_assert(kMassGroups * 2 == kCompactGroups);

__global__ void __launch_bounds__(kMassThreads)
compact_mass(const float* __restrict__ logits, const SamplerParams p, CompactRow* rows) {
    const int b = blockIdx.x, t = blockIdx.y, i = threadIdx.x, lane = i & 31;
    CompactRow& r = rows[t];
    const float mx = wide_value(r.cut);
    if (!isfinite(mx)) return;
    // Without a floor, -8 only bounds the trial prefix. The mass check decides whether it suffices.
    const unsigned cut = wide_key(mx + (p.min_p > 0.f ? logf(p.min_p) : -8.f));
    const float* l = logits + (size_t) t * kCompactVocab;
    double sum = 0.;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int id = (b + j * kMassGroups) * kMassThreads + i;
        const unsigned k = wide_key(masked_logit(l, id, p));
        sum += exp((double) wide_value(k) - (double) mx);
        compact_append(r, k, cut, id);
    }
#pragma unroll
    for (int off = 16; off; off >>= 1) sum += __shfl_xor_sync(kFullMask, sum, off);
    __shared__ double parts[kMassThreads / 32];
    if (!lane) parts[i >> 5] = sum;
    __syncthreads();
    if (i < 32) {
        sum = lane < kMassThreads / 32 ? parts[lane] : 0.;
#pragma unroll
        for (int off = 16; off; off >>= 1) sum += __shfl_xor_sync(kFullMask, sum, off);
        if (!lane) {
            r.peak[2 * b] = __double2loint(sum);
            r.peak[2 * b + 1] = __double2hiint(sum);
        }
    }
}

// Use the same double terms as the wide pass. Conservative ambiguity
// detection covers both summation orders. With N <= 262144 nonnegative
// terms, even a serial sum has gamma_N < 3e-11. A comparison near the
// boundary is resolved by retrying the original sampler with the same seed.
__device__ __forceinline__ int compact_nucleus(const CompactRow& r, const SamplerParams& p,
                                               int n, unsigned long long item) {
    const int i = threadIdx.x, lane = i & 31, w = i >> 5;
    __shared__ int keep;
    __shared__ double parts[32], ends[32], total;
    if (!i) keep = kCompactCap + 1;
    double a = i < kMassGroups ? __hiloint2double(r.peak[2 * i + 1], r.peak[2 * i]) : 0.;
    const float mx = wide_value(r.cut);
    double cum = i < n ? exp((double) wide_value((unsigned) (item >> 32)) - (double) mx) : 0.;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const double v = __shfl_up_sync(kFullMask, cum, off);
        if (lane >= off) cum += v;
        a += __shfl_xor_sync(kFullMask, a, off);
    }
    if (lane == 31) {
        parts[w] = a;
        ends[w] = cum;
    }
    __syncthreads();
    if (w == 0) {
        double sum = parts[lane], c = ends[lane];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const double v = __shfl_up_sync(kFullMask, c, off);
            if (lane >= off) c += v;
            sum += __shfl_xor_sync(kFullMask, sum, off);
        }
        if (!lane) total = sum;
        ends[lane] = c;
    }
    __syncthreads();
    if (w) cum += ends[w - 1];
    const double margin = cum - (double) p.top_p * total;
    if (i < n) {
        if (fabs(margin) <= 1.e-9 * total) atomicMin(&keep, -1);
        else if (margin > 0.) atomicMin(&keep, i + 1);
    }
    __syncthreads();
    if (keep < 0 || !isfinite(total) || total < 1. || (!p.min_p && keep > n)) return -1;
    return min(n, max(p.min_keep, keep));
}

template <bool bounded, bool drawn = false, bool nucleus = false>
__global__ void __launch_bounds__(kCompactCap)
compact_draw(const CompactRow* __restrict__ rows, const SamplerParams p, int* __restrict__ out) {
    const int i = threadIdx.x, t = blockIdx.x;
    const CompactRow& r = rows[t];
    int n = r.n;
    if (n > kCompactCap || n < (bounded ? p.top_k : 1)) {
        if (i == 0) out[t] = -1;
        return;
    }
    __shared__ unsigned long long buf[kCompactCap];
    unsigned long long item = i < n ? r.item[i] : ~0ull;
    item = compact_sort(item, buf, n);
    if constexpr (nucleus) {
        n = compact_nucleus(r, p, n, item);
        if (n < 1) {
            if (i == 0) out[t] = -1;
            return;
        }
    }
    if constexpr (bounded) {
        // The finite top-k list is in descending order. Both transforms
        // preserve it. Compute each term once, with one writer per location.
        // The ordered sums and rounded quotients match sampled_tail_warp.
        __shared__ double plain[64], scaled[64], prefix[64], total;
        __shared__ int keep, result;
        __shared__ int ids[drawn ? 64 : 1];
        if constexpr (drawn) {
            if (i < p.top_k) ids[i] = (int) item;
        }
        __shared__ float mx;
        const float inv = 1.f / p.temperature;
        const float value = i < p.top_k ? wide_value((unsigned) (item >> 32)) : 0.f;
        if (i == 0) {
            mx = value;
            keep = p.top_k;
            result = p.top_k;
        }
        __syncthreads();
        if (i < p.top_k) {
            plain[i] = exp((double) value - (double) mx);
            scaled[i] = exp((double) (value * inv) - (double) (mx * inv));
            if (p.min_p > 0.f && value < mx + logf(p.min_p)) atomicMin(&keep, i);
        }
        __syncthreads();
        if (i == 0 && p.top_p < 1.f) {
            double v = 0.;
#pragma unroll 8
            for (int j = 0; j < p.top_k; ++j) v += plain[j];
            total = v;
        }
        if (i == 32) {
            double v = 0.;
#pragma unroll 8
            for (int j = 0; j < p.top_k; ++j) prefix[j] = (v += scaled[j]);
        }
        __syncthreads();
        if (i < p.top_k && p.top_p < 1.f) plain[i] = plain[i] / total;
        __syncthreads();
        if (i == 0 && p.top_p < 1.f) {
            double v = 0.;
#pragma unroll 8
            for (int j = 0; j < p.top_k; ++j) {
                v += plain[j];
                if (v >= (double) p.top_p) {
                    keep = min(keep, max(j + 1, p.min_keep));
                    break;
                }
            }
        }
        __syncthreads();
        if (i < keep) scaled[i] = scaled[i] / prefix[keep - 1];
        __syncthreads();
        if (i == 0) {
            const double u = (double) philox_uniform(row_seed(p, t), row_counter(p, t));
            double v = 0.;
            result = max(0, keep - 1);
#pragma unroll 8
            for (int j = 0; j < keep; ++j) {
                v += scaled[j];
                if (u < v) { result = j; break; }
            }
        }
        __syncthreads();
        if constexpr (drawn) {
            if (i == 0) {
                const int pick = ids[result];
                out[t] = t < p.n_drawn && keep > 0
                    ? drawn_pick(ids, [&](int j) { return scaled[j]; }, keep, p, t, pick)
                    : pick;
            }
        } else if (i == result) out[t] = (int) item;
    } else {
        // n <= kWideChunks makes C=1. Retain the original double-precision
        // tree, including all 32 warp totals, and test the same strict boundary.
        __shared__ double warp_incl[32];
        __shared__ float smx;
        __shared__ int pi;
        const float inv = 1.f / p.temperature;
        const float x = i < n ? wide_value((unsigned) (item >> 32)) : 0.f;
        if (i == 0) {
            smx = x * inv;
            pi = n - 1;
        }
        __syncthreads();
        const double term = i < n ? exp((double) (x * inv) - (double) smx) : 0.;
        const int lane = i & 31, w = i >> 5;
        double incl = term;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const double o = __shfl_up_sync(kFullMask, incl, off);
            if (lane >= off) incl = incl + o;
        }
        const double lane_excl = __shfl_up_sync(kFullMask, incl, 1);
        if (lane == 31) warp_incl[w] = incl;
        __syncthreads();
        if (w == 0) {
            double z = warp_incl[lane];
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const double o = __shfl_up_sync(kFullMask, z, off);
                if (lane >= off) z = z + o;
            }
            warp_incl[lane] = z;
        }
        __syncthreads();
        const double prefix = (w > 0 ? warp_incl[w - 1] : 0.) + (lane > 0 ? lane_excl : 0.);
        const double u = (double) philox_uniform(row_seed(p, t), row_counter(p, t));
        const double total = warp_incl[31];
        bool hit = i < n && u * total < prefix + term;
        if constexpr (drawn) {
            // C=1 on both compact wide paths. The same sparse overlaps and strict
            // threshold as sampler_wide_out_kernel, one thread per sorted ID.
            if (t < p.n_drawn) {
                __shared__ int pos[4], accepted;
                __shared__ double common[4];
                if (i < 4) {
                    pos[i] = n;
                    common[i] = 0.;
                }
                if (i == 0) {
                    accepted = -1;
                    pi = n;
                }
                __syncthreads();
                const int id = (int) item;
                double q = 0.;
                const double prob = term / total;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (i < n && p.q_ids[4*t+j] == id) {
                        q = (double) p.q_p[4*t+j];
                        pos[j] = i;
                        common[j] = fmin(prob, q);
                    }
                }
                if (i < n && id == p.drafts[t] && q > 0. &&
                    (prob >= q || (double) philox_uniform(row_seed(p, t), row_counter(p, t), kPhiloxKeep) * q < prob))
                    accepted = i;
                __syncthreads();
                if (accepted >= 0) {
                    if (i == accepted) out[t] = id;
                    return;
                }
                double before = 0., overlap = 0.;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    overlap += common[j];
                    if (pos[j] < i) before += common[j];
                }
                const double mass = 1. - overlap;
                hit = i < n && mass > 0. && prob > q && u * mass < (prefix / total - before) + (prob - q);
            }
        }
        const unsigned hits = __ballot_sync(kFullMask, hit);
        if (lane == 0 && hits) atomicMin(&pi, w * 32 + __ffs(hits) - 1);
        __syncthreads();
        if (i == pi && (!drawn || i < n)) out[t] = (int) item;
        if constexpr (drawn) {
            if (i == 0 && pi == n) out[t] = -1;
        }
    }
}

}  // namespace

bool try_sample_compact(const float* logits, int rows, int vocab, const SamplerParams& p,
                        int* out, void* scratch, size_t bytes, void* stream) {
    const bool bounded = p.top_k > 32 && p.top_k <= kSamplerNarrowMax &&
                         p.top_p > 0.f && p.top_p <= 1.f && p.min_p >= 0.f && p.min_p <= 1.f;
    const bool floor = p.top_k <= 0 && p.top_p == 1.f && p.min_p > 0.f && p.min_p <= 1.f;
    const bool nucleus = p.top_k <= 0 && p.top_p > 0.f && p.top_p < 1.f && p.min_p >= 0.f &&
                         p.min_p <= 1.f && p.min_keep == 1 && !p.logit_bias;
    const bool drawn = p.draw_drafts && p.n_drawn > 0 && p.n_drawn < rows && p.q_n == 4 &&
                       rows <= 32 && !p.row_seeds && !p.row_counters &&
                       p.drafts && p.q_ids && p.q_p;
    if ((!bounded && !floor && !nucleus) || vocab != kCompactVocab || rows < 1 || rows > kCompactMaxRows ||
        !logits || !out || !scratch || (uintptr_t) scratch % alignof(CompactRow) ||
        bytes < (size_t) rows * sizeof(CompactRow) || p.greedy ||
        !(p.temperature >= .25f && p.temperature <= 2.f) || p.think_temperature >= 0.f ||
        p.penalty_last_n != 0 || p.row_offsets ||
        p.allow_mask || p.top_ids || p.n_top || (!drawn && (p.n_drawn || p.drafts || p.q_ids || p.q_p)) ||
        p.xtc_prob > 0.f || p.tfs_z > 0.f || (p.typical_p > 0.f && p.typical_p < 1.f) ||
        p.top_a > 0.f || p.dyna_low != p.dyna_high || p.smooth_factor > 0.f) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    CompactRow* r = (CompactRow*) scratch;
    const dim3 grid(kCompactGroups, rows);
    compact_peaks<<<grid, kCompactThreads, 0, s>>>(logits, p, r);
    if (nucleus) {
        compact_limit<false, true><<<rows, kCompactGroups, 0, s>>>(r, p);
        compact_mass<<<dim3(kMassGroups, rows), kMassThreads, 0, s>>>(logits, p, r);
        if (drawn) compact_draw<false, true, true><<<rows, kCompactCap, 0, s>>>(r, p, out);
        else compact_draw<false, false, true><<<rows, kCompactCap, 0, s>>>(r, p, out);
        return true;
    }
    if (bounded) compact_limit<true><<<rows, kCompactGroups, 0, s>>>(r, p);
    else compact_limit<false><<<rows, kCompactGroups, 0, s>>>(r, p);
    compact_collect<<<grid, kCompactThreads, 0, s>>>(logits, p, r);
    if (bounded && drawn) compact_draw<true, true><<<rows, kCompactCap, 0, s>>>(r, p, out);
    else if (bounded) compact_draw<true><<<rows, kCompactCap, 0, s>>>(r, p, out);
    else if (drawn) compact_draw<false, true><<<rows, kCompactCap, 0, s>>>(r, p, out);
    else compact_draw<false><<<rows, kCompactCap, 0, s>>>(r, p, out);
    return true;
}

}  // namespace basalt::kernels
