// src/kernels/cuda/sampler.cu - the sampler chain, in llama.cpp's order.
//
//     penalties -> top_k -> top_a -> tfs -> typical -> top_p -> min_p -> xtc -> temperature -> pick
//
// koboldcpp's default order (gpttype_adapter.cpp SampleLogits): rep_pen, top_k, top_a, tfs, typical, top_p
// (+ min_p), temp; xtc sits before the temperature stage as llama.cpp's does.  The list filters and
// dynatemp/smoothing are koboldcpp's semantics (sample_top_a / sample_tail_free / sampler_typical /
// llama_sample_xtc_apply / sample_entropy / sample_temperature) and need top_k <= 64 (request_parse refuses
// them wider).
//
// THE ORDER IS THE WHOLE CONTENT OF THIS FILE.  llama.cpp builds its chain by walking `params.samplers`, whose default
// is { PENALTIES, DRY, TOP_N_SIGMA, TOP_K, TYPICAL_P, TOP_P, MIN_P, XTC, TEMPERATURE } - ONE penalties stage, first,
// and TEMPERATURE AFTER THE TRUNCATION FILTERS.  Every order produces a valid token, so only a comparison at the
// distribution level can tell them apart; the parity test does that against an independently computed distribution.
//
// `sampler_greedy_kernel` is the plain argmax, one block per token over the vocabulary (with thread-block clusters and without penalties,
// `sampler_greedy_cluster_kernel`: the same token from a cluster of 8 CTAs per row).  The sampled chain has these
// implementations, which pick the same token, bit for bit:
//   - the SORTED SPLIT (top_k <= 32, the engine's): `sampler_sort_kernel` cuts each row into 4,096-logit blocks over
//     the whole GPU, each finds its first k with bitonic networks, and the row's last block merges the lists and runs
//     the tail (`sampled_tail_pair`), all in one launch;
//   - the ROUNDS SPLIT (a wider top_k): `sampler_fused_kernel`, the same blocks with k warp-argmax rounds each, also in
//     one launch, and `sampled_tail_warp`;
//   - the two-launch split (the parity test's reference): `sampler_split_part_kernel` keeps each block's top_k and
//     `sampler_split_merge_kernel` merges the lists and runs `sampled_tail_warp`;
//   - `sampler_one_block_kernel` (the fallback when no split can run): one block per token, `top_k` block-argmax
//     rounds, each over the logits after the previous pick.
// `sampled_tail_warp` and `sampled_tail_pair` run top_p / min_p / temperature / draw with the same arithmetic.
// A list longer than 64 (top_k 0 = the whole vocabulary, or top_k > 64) takes the WIDE PATH: each row's penalised
// logits sorted in the selection order (`sampler_wide_keys_kernel`, a radix sort), then `sampler_wide_tail_kernel`,
// the same arithmetic over the sorted list.
#include "basalt/kernels/sampler.hpp"
#include "basalt/core/diag.hpp"
#include "philox.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

__device__ __forceinline__ uint64_t row_counter(const SamplerParams& p, int t) {
    return p.counter + (uint64_t) (p.row_offsets ? p.row_offsets[t] : t);
}

// `count_in_history` and the penalty application, transcribed from `llama_sampler_penalties_apply`.
// The repeat penalty MULTIPLIES for non-positive logits and DIVIDES for positive ones - dividing
// unconditionally is the natural reading of the source paper and it INVERTS the penalty on half the
// vocabulary.  The presence penalty is `float(count > 0)`, a boolean, not the count.
__device__ __forceinline__ int history_count(const int* __restrict__ h, int n, int v) {
    int c = 0;
    for (int i = 0; i < n; ++i) if (h[i] == v) ++c;
    return c;
}

__device__ __forceinline__ float apply_penalties(float logit, int count, const SamplerParams& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

__device__ __forceinline__ bool token_allowed(const SamplerParams& p, int v) {
    return !p.allow_mask || ((p.allow_mask[v >> 5] >> (v & 31)) & 1u) != 0u;
}

__device__ __forceinline__ float masked_logit(const float* l, int v, const SamplerParams& p) {
    if (!token_allowed(p, v)) return __int_as_float(0xff800000);
    return p.logit_bias ? l[v] + p.logit_bias[v] : l[v];
}

/// /// **THE GREEDY ARGMAX, ONE BLOCK PER TOKEN, COVERING THE VOCABULARY.**
/// ///
/// /// **WHY THIS IS A SEPARATE KERNEL AND NOT A BRANCH.**  The decode path has `n_tokens == 1`, so a grid over TOKENS
/// /// with 64 threads would leave 63 threads exiting at once and ONE THREAD walking the whole vocabulary in a
/// /// dependent loop on one SM.  Parallelising the scan inside such a kernel is WRONG: with one thread per token, a
/// /// block reduction over the vocabulary has nothing to reduce, and the threads that returned early are not there for
/// /// `__syncthreads` or `__shfl_down_sync`.  The grid has to be over tokens with the BLOCK over the vocabulary, which
/// /// is a different launch configuration and therefore a different kernel.
/// ///
/// /// **THE TIE RULE IS THE WHOLE CORRECTNESS ARGUMENT.**  A serial scan walks `v` ascending with `if (s > bv)`, so
/// /// the LOWEST index wins a tie.  Each thread keeps that rule over its own strided subset and the reduction resolves
/// /// two candidates by taking the larger value and, on equality, the SMALLER index - the same total order.
__global__ void sampler_greedy_kernel(const float* __restrict__ logits, int n_vocab,
                                      const int* __restrict__ history, int history_len, const SamplerParams p,
                                      int pmin, int plen, int* __restrict__ out) {
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    (void) pmin;
    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = plen < history_len ? plen : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;          // the window is the TAIL
    }

    // PENALTY MEMBERSHIP AS A BITMAP.  The history touches at most `hlen` tokens of a quarter-million vocabulary, but
    // a `history_count` per candidate per argmax round costs O(k x n_vocab x hlen) integer compares.  A shared bitmap
    // gives an O(1) membership test, and only the (at most hlen) hits pay the count scan; the counts - and therefore
    // every sampled value - are exactly what the per-candidate scan produces.
    extern __shared__ unsigned int penal_bits[];
    const int bits_words = (int) ((n_vocab + 31) / 32);
    // The gate needs a NON-EMPTY WINDOW (`hlen > 0`): the launch sizes the shared bitmap only when penalties
    // are on, so a caller handing over a history buffer with `penalty_last_n == 0` must not touch it.
    const bool use_bits = hrow != nullptr && hlen > 0 && bits_words > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < bits_words; w += blockDim.x) penal_bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x)
            if (hrow[i] >= 0 && hrow[i] < n_vocab)   // an id outside the vocabulary is never a candidate
                atomicOr(&penal_bits[hrow[i] >> 5], 1u << (hrow[i] & 31));
        __syncthreads();
    }
    auto hit_count = [&](int v) -> int {
        if (!use_bits || !(penal_bits[v >> 5] & (1u << (v & 31)))) return 0;
        return history_count(hrow, hlen, v);
    };

    // `n_vocab` is the "no candidate" index: it loses every comparison to a real one, so a thread with no
    // elements contributes nothing rather than contributing a bogus zero.
    float bv = __int_as_float(0xff800000);   // -inf
    int best = n_vocab;
    for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
        if (!token_allowed(p, v)) continue;
        const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v], hit_count(v), p);
        if (s > bv) { bv = s; best = v; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int oi = __shfl_down_sync(0xFFFFFFFFu, best, off);
        if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = best; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) ((blockDim.x + 31) >> 5);
        float wv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        int wi = lane < nw ? si[lane] : n_vocab;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        // A tie between two `-inf` candidates leaves `wi == n_vocab`, and the serial version answered 0.
        if (lane == 0) out[t] = (wi < n_vocab) ? wi : 0;
    }
}

/// /// **THE SAME ARGMAX ON A THREAD-BLOCK CLUSTER, FOR THE CALLS WITHOUT PENALTIES.**  One block per token
/// /// reading a long row on one SM with one load in flight per thread is latency-bound, for every verify window and
/// /// every draft step.  Here a cluster of `kAmCtas` CTAs shares the row, each thread keeps four loads in flight, and
/// /// the CTAs' results meet in CTA 0's shared memory (distributed shared memory).
/// ///
/// /// The answer is a function of the row alone, so it is the one-block kernel's bit for bit: the LOWEST index whose value
/// /// is the largest non-NaN value above -inf (each thread walks its elements in ascending order with a strict `>`, and
/// /// every merge takes the larger value or, on equality, the smaller index - an order-free rule), and 0 when there is
/// /// none (all -inf / NaN), as there.  NaN never wins a `>`.
/// ///
/// /// Barriers: a relaxed cluster arrive at entry, waited before the remote store (CTA 0 must be running); each CTA's
/// /// result goes to slot `rank` of CTA 0, released by the next arrive; CTAs 1.. then exit (a cluster wait counts the
/// /// threads that have not exited) and CTA 0 waits, reads its own slots, and writes the token.
constexpr int kAmCtas = 8;      // CTAs per token (the portable cluster size)
constexpr int kAmThreads = 1024;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define AM_CLUSTER 1
#else
#define AM_CLUSTER 0     // older targets: a trap, never launched (sample_greedy_cluster checks)
#endif
#if AM_CLUSTER
__device__ __forceinline__ void am_take(float s, int v, float& bv, int& best) {
    if (s > bv) { bv = s; best = v; }
}
__device__ __forceinline__ void am_merge(float ov, int oi, float& bv, int& best) {
    if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
}
#endif
// grid (kAmCtas, n_tokens), cluster (kAmCtas, 1, 1), kAmThreads threads
__global__ void __launch_bounds__(kAmThreads) sampler_greedy_cluster_kernel(const float* __restrict__ logits,
                                                                            int n_vocab, int* __restrict__ out) {
#if AM_CLUSTER
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float cv[kAmCtas];    // on CTA 0: each CTA's result
    __shared__ int ci[kAmCtas];
    unsigned rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    const float* l = logits + (size_t) blockIdx.y * n_vocab;
    float bv = __int_as_float(0xff800000);   // -inf; `n_vocab` is "no candidate", as in sampler_greedy_kernel
    int best = n_vocab;
    constexpr int S = kAmCtas * kAmThreads;
    int v = (int) rank * kAmThreads + (int) threadIdx.x;
    for (; v + 3 * S < n_vocab; v += 4 * S) {   // four independent loads, then taken in ascending order
        const float x0 = l[v], x1 = l[v + S], x2 = l[v + 2 * S], x3 = l[v + 3 * S];
        am_take(x0, v, bv, best);
        am_take(x1, v + S, bv, best);
        am_take(x2, v + 2 * S, bv, best);
        am_take(x3, v + 3 * S, bv, best);
    }
    for (; v < n_vocab; v += S) am_take(l[v], v, bv, best);
    for (int off = 16; off > 0; off >>= 1)
        am_merge(__shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, best, off), bv, best);
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = best; }
    __syncthreads();
    if (warp == 0) {
        bv = sv[lane];
        best = si[lane];
        for (int off = 16; off > 0; off >>= 1)
            am_merge(__shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, best, off), bv, best);
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");   // CTA 0 runs
    if (threadIdx.x == 0) {
        uint64_t a;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &cv[rank]), "r"(0u));
        *reinterpret_cast<float*>(a) = bv;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &ci[rank]), "r"(0u));
        *reinterpret_cast<int*>(a) = best;
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    if (rank != 0) return;
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (warp == 0) {
        bv = lane < kAmCtas ? cv[lane] : __int_as_float(0xff800000);
        best = lane < kAmCtas ? ci[lane] : n_vocab;
        for (int off = 16; off > 0; off >>= 1)
            am_merge(__shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, best, off), bv, best);
        if (lane == 0) out[blockIdx.y] = (best < n_vocab) ? best : 0;
    }
#else
    (void) logits; (void) n_vocab; (void) out;
    __trap();
#endif
}

/// The cluster argmax above, then on CTA 0 the pick's probability with row_top_prob_kernel's arithmetic in its order
/// (kAmThreads threads, the same strided sums, warp tree and serial finish), then the subset map: one launch for what
/// was three, every output bitwise the same.  grid (kAmCtas, n_tokens), cluster (kAmCtas, 1, 1), kAmThreads threads.
__global__ void __launch_bounds__(kAmThreads) sampler_greedy_top_prob_cluster_kernel(const float* __restrict__ logits,
                                                                                     int n_vocab,
                                                                                     const int32_t* __restrict__ map,
                                                                                     int* __restrict__ out,
                                                                                     float* __restrict__ probs) {
#if AM_CLUSTER
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float cv[kAmCtas];
    __shared__ int ci[kAmCtas];
    __shared__ float part[32];
    __shared__ int pick;
    unsigned rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    const float* l = logits + (size_t) blockIdx.y * n_vocab;
    float bv = __int_as_float(0xff800000);
    int best = n_vocab;
    constexpr int S = kAmCtas * kAmThreads;
    int v = (int) rank * kAmThreads + (int) threadIdx.x;
    for (; v + 3 * S < n_vocab; v += 4 * S) {
        const float x0 = l[v], x1 = l[v + S], x2 = l[v + 2 * S], x3 = l[v + 3 * S];
        am_take(x0, v, bv, best);
        am_take(x1, v + S, bv, best);
        am_take(x2, v + 2 * S, bv, best);
        am_take(x3, v + 3 * S, bv, best);
    }
    for (; v < n_vocab; v += S) am_take(l[v], v, bv, best);
    for (int off = 16; off > 0; off >>= 1)
        am_merge(__shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, best, off), bv, best);
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = best; }
    __syncthreads();
    if (warp == 0) {
        bv = sv[lane];
        best = si[lane];
        for (int off = 16; off > 0; off >>= 1)
            am_merge(__shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, best, off), bv, best);
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (threadIdx.x == 0) {
        uint64_t a;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &cv[rank]), "r"(0u));
        *reinterpret_cast<float*>(a) = bv;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &ci[rank]), "r"(0u));
        *reinterpret_cast<int*>(a) = best;
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    if (rank != 0) return;
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (warp == 0) {
        bv = lane < kAmCtas ? cv[lane] : __int_as_float(0xff800000);
        best = lane < kAmCtas ? ci[lane] : n_vocab;
        for (int off = 16; off > 0; off >>= 1)
            am_merge(__shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, best, off), bv, best);
        if (lane == 0) pick = (best < n_vocab) ? best : 0;
    }
    __syncthreads();
    const int id = pick;
    // row_top_prob_kernel's loop and reductions, unchanged
    const float m = l[id];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) s += __expf(l[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) tot += part[w];
        probs[blockIdx.y] = 1.0f / tot;
        out[blockIdx.y] = map != nullptr ? map[id] : id;
    }
#else
    (void) logits; (void) n_vocab; (void) map; (void) out; (void) probs;
    __trap();
#endif
}

// ---- the sampled list, in selection order ----
//
// THE SELECTION ORDER.  The rounds rank a candidate (value, id) before (value', id') when value > value', or value ==
// value' and id < id' - each thread's ascending scan keeps the first maximum it meets (strict `>`), and the reductions
// resolve a tie to the lower id.  That is a strict total order (-0 and +0 compare equal and fall to the id), so round
// i picks the i-th logit of the order.  NaN and -inf are never picked (`s > bv` from -inf fails); a round that finds
// nothing yields the SENTINEL (-inf, n_vocab), stored as id 0.

constexpr int kSelMax = kSamplerNarrowMax;   // the widest list the top_k kernels keep; a longer one takes the wide path
constexpr unsigned kFullMask = 0xFFFFFFFFu;

// the list length: top_k as given, 0 (off) the whole vocabulary, never more than the vocabulary
__host__ __device__ __forceinline__ int sampled_k(int top_k, int n_vocab) {
    return (top_k > 0 && top_k < n_vocab) ? top_k : n_vocab;
}

// (bv, bi) <- the first of (bv, bi) and (ov, oi) in the selection order
__device__ __forceinline__ void take_first(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

// The first of the warp's 32 candidates, left in EVERY lane.  An XOR butterfly is exact here: "the first of two" is
// associative and commutative in a strict total order (two lanes never hold different candidates that compare
// equal - an id is in one lane at most, and two sentinels are the same pair), so every lane ends with the same pair.
__device__ __forceinline__ void warp_first(float& bv, int& bi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(kFullMask, bv, off);
        const int oi = __shfl_xor_sync(kFullMask, bi, off);
        take_first(bv, bi, ov, oi);
    }
}

/// Row t's token under a drawn draft (one thread, after the row's final distribution: prob(i) for ids[0 .. n), n > 0):
/// the draft kept with probability min(1, p(d) / q(d)) on the keep stream, else the residual max(p - q, 0) drawn with the
/// row's own uniform.  `pick`, the plain draw, stands when the residual has no mass left (only by rounding: an empty
/// residual means p <= q everywhere, which keeps the draft).
template <class Prob>
__device__ int drawn_pick(const int* ids, Prob prob, int n, const SamplerParams& p, int t, int pick) {
    const int d = p.drafts[t];
    const int* qi = p.q_ids + (size_t) t * p.q_n;
    const float* qp = p.q_p + (size_t) t * p.q_n;
    const auto q_of = [&](int v) {
        for (int j = 0; j < p.q_n; ++j)
            if (qi[j] == v) return (double) qp[j];
        return 0.0;
    };
    double pd = 0.0;
    for (int i = 0; i < n; ++i)
        if (ids[i] == d) { pd = prob(i); break; }
    const double qd = q_of(d);
    const float keep = philox_uniform(p.seed, row_counter(p, t), kPhiloxKeep);
    if (qd > 0.0 && (pd >= qd || (double) keep * qd < pd)) return d;
    double mass = 0.0;
    for (int i = 0; i < n; ++i) mass += fmax(prob(i) - q_of(ids[i]), 0.0);
    if (!(mass > 0.0)) return pick;
    const double thr = (double) philox_uniform(p.seed, row_counter(p, t)) * mass;
    double cum = 0.0;
    int last = -1;
    for (int i = 0; i < n; ++i) {
        const double r = fmax(prob(i) - q_of(ids[i]), 0.0);
        if (r <= 0.0) continue;
        cum += r;
        last = i;
        if (thr < cum) return ids[i];
    }
    return last >= 0 ? ids[last] : pick;
}

// The horde/koboldcpp list filters, after top_k and before top_p (koboldcpp's default order: top_k, top_a,
// tfs, typical, top_p).  `x` holds the list's logits in selection order (sorted descending) and the filters
// only NARROW n_keep.  Each softmaxes the surviving list into `scr` (k doubles, the caller's top_p terms are
// free until top_p runs).  One warp: lane 0 runs every ordered sum exactly like the tail's top_p, so both
// tails and all narrow variants agree bitwise.  The semantics are koboldcpp's (gpttype_adapter.cpp):
// top_a keeps p >= top_a * p_max^2 (sample_top_a); tfs cuts where the normalized second-derivative mass
// exceeds z - koboldcpp compares against z, llama.cpp against 1 - z (sample_tail_free); typical re-orders by
// |shifted score| and keeps the smallest set holding typical_p of the original mass (sampler_typical): that set
// is not a prefix of the list, so its tokens are moved to the front of x / ids, in their list order.
// xtc is not here: koboldcpp runs it after the temperature step, on that step's probabilities.
__device__ __forceinline__ int tail_list_filters(float* x, int* ids, int k, int n_keep, const SamplerParams& p,
                                                 double* scr) {
    const int lane = (int) (threadIdx.x & 31);
    auto softmax_into = [&](int n) {
        float mx = x[0];
        for (int i = 1; i < n; ++i) mx = fmaxf(mx, x[i]);
        for (int i = lane; i < n; i += 32) scr[i] = exp((double) (x[i] - mx));
        __syncwarp();
        double sum = 0.0;
        if (lane == 0) for (int i = 0; i < n; ++i) sum += scr[i];
        sum = __shfl_sync(kFullMask, sum, 0);
        __syncwarp();
        for (int i = lane; i < n; i += 32) scr[i] = scr[i] / sum;
        __syncwarp();
    };
    if (p.top_a > 0.0f && n_keep > 1) {
        softmax_into(n_keep);
        if (lane == 0) {
            const float thresh = p.top_a * (float) scr[0] * (float) scr[0];
            for (int i = p.min_keep; i < n_keep; ++i)
                if ((float) scr[i] < thresh) { n_keep = i; break; }
        }
        n_keep = __shfl_sync(kFullMask, n_keep, 0);
    }
    if (p.tfs_z > 0.0f && p.tfs_z < 1.0f && n_keep > 2) {
        softmax_into(n_keep);
        if (lane == 0) {
            double dsum = 0.0;
            for (int i = 0; i + 2 < n_keep; ++i)
                dsum += fabs((scr[i] - scr[i + 1]) - (scr[i + 1] - scr[i + 2]));
            if (dsum > 1e-6) {
                double cum = 0.0;
                for (int i = 0; i + 2 < n_keep; ++i) {
                    cum += fabs((scr[i] - scr[i + 1]) - (scr[i + 1] - scr[i + 2])) / dsum;
                    if (cum > (double) p.tfs_z && i >= p.min_keep) { n_keep = i; break; }
                }
            }
        }
        n_keep = __shfl_sync(kFullMask, n_keep, 0);
    }
    if (p.typical_p > 0.0f && p.typical_p < 1.0f && n_keep > 1) {
        softmax_into(n_keep);
        if (lane == 0) {
            double entropy = 0.0;
            for (int i = 0; i < n_keep; ++i) entropy += -(double) scr[i] * ::log((double) scr[i]);
            float score[64];
            int idx[64];
            for (int i = 0; i < n_keep; ++i) {
                score[i] = fabsf(-logf((float) scr[i]) - (float) entropy);
                idx[i] = i;
            }
            for (int i = 1; i < n_keep; ++i) {              // insertion sort by score, ascending
                const float s = score[i];
                const int d = idx[i];
                int j = i - 1;
                while (j >= 0 && score[j] > s) { score[j + 1] = score[j]; idx[j + 1] = idx[j]; --j; }
                score[j + 1] = s;
                idx[j + 1] = d;
            }
            float cum = 0.0f;
            int last = n_keep;
            for (int i = 0; i < n_keep; ++i) {
                cum += (float) scr[idx[i]];
                if (cum > p.typical_p && (p.min_keep == 0 || i >= p.min_keep - 1)) { last = i + 1; break; }
            }
            bool kept[64] = {};
            for (int i = 0; i < last; ++i) kept[idx[i]] = true;
            int j = 0;                                     // the kept tokens, in their list order, to the front
            for (int i = 0; i < n_keep; ++i)
                if (kept[i]) { x[j] = x[i]; ids[j] = ids[i]; ++j; }
            n_keep = j;
        }
        n_keep = __shfl_sync(kFullMask, n_keep, 0);
    }
    return n_keep;
}

// XTC (llama_sample_xtc_apply): with chance xtc_prob, drop the top tokens at or above xtc_thresh and keep the
// tail below it (an anti-repetition cut; the survivors stay in the list's order).  koboldcpp/llama.cpp draw
// this from the sampler's own stream - here it is a Philox stream tagged apart from the pick's, so toggling
// xtc does not shift the pick draws.  Returns the new n_keep, the survivors moved to the front of x / ids.
__device__ __forceinline__ int tail_xtc(float* x, int* ids, int n_keep, const SamplerParams& p, int t, double* scr) {
    const int lane = (int) (threadIdx.x & 31);
    if (p.xtc_prob <= 0.0f || p.xtc_thresh > 0.5f || n_keep < 2) return n_keep;
    const float u = philox_uniform(p.seed, row_counter(p, t), kPhiloxXtc);
    if (u > p.xtc_prob) return n_keep;
    float mx = x[0];
    for (int i = 1; i < n_keep; ++i) mx = fmaxf(mx, x[i]);
    for (int i = lane; i < n_keep; i += 32) scr[i] = exp((double) (x[i] - mx));
    __syncwarp();
    double sum = 0.0;
    if (lane == 0) for (int i = 0; i < n_keep; ++i) sum += scr[i];
    sum = __shfl_sync(kFullMask, sum, 0);
    __syncwarp();
    for (int i = lane; i < n_keep; i += 32) scr[i] = scr[i] / sum;
    __syncwarp();
    if (lane == 0) {
        int pos_last = 0;
        for (int i = 0; i < n_keep; ++i)
            if ((float) scr[i] >= p.xtc_thresh) pos_last = i; else break;
        if (n_keep - pos_last >= p.min_keep && pos_last > 0) {
            for (int i = 0; i < n_keep - pos_last; ++i) { x[i] = x[i + pos_last]; ids[i] = ids[i + pos_last]; }
            n_keep -= pos_last;
        }
    }
    n_keep = __shfl_sync(kFullMask, n_keep, 0);
    __syncwarp();
    return n_keep;
}

// The temperature stage: the survivors' logits divided by the temperature in place - the same float multiply
// the pick's inv_t applied, so with dynatemp and smoothing off the pick sees the old arithmetic bitwise - then
// koboldcpp's dynamic temperature replacing that scale when its range is set (temp' = low + (high - low) *
// (the survivors' normalized softmax entropy)^exp, sample_entropy), then the smoothing transform
// (sample_temperature's tail: l' = -(k*sf*(l-h)^2) + (s*sf*(l-h)^3) + h, h the divided maximum,
// k = (3 - curve)/2, s = (curve - 1)/2).  The pick softmaxes the transformed logits.
__device__ __forceinline__ void tail_temp_stage(float* x, int n_keep, const SamplerParams& p, double* scr) {
    const int lane = (int) (threadIdx.x & 31);
    if (n_keep <= 1) return;
    float scale = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    if (p.dyna_low != p.dyna_high) {
        float mx = x[0];
        for (int i = 1; i < n_keep; ++i) mx = fmaxf(mx, x[i]);
        for (int i = lane; i < n_keep; i += 32) scr[i] = exp((double) (x[i] - mx));
        __syncwarp();
        double sum = 0.0;
        if (lane == 0) for (int i = 0; i < n_keep; ++i) sum += scr[i];
        sum = __shfl_sync(kFullMask, sum, 0);
        __syncwarp();
        double entropy = 0.0;
        if (lane == 0)
            for (int i = 0; i < n_keep; ++i) {
                const double q = scr[i] / sum;
                entropy -= q * ::log(q);
            }
        entropy = __shfl_sync(kFullMask, entropy, 0);
        const float normalized = (float) entropy / logf((float) n_keep);   // max_entropy = -log(1/n_keep)
        const float dyn = p.dyna_low + (p.dyna_high - p.dyna_low) * powf(normalized, p.dyna_exp);
        scale = 1.0f / fmaxf(dyn, 1e-6f);
    }
    if (scale != 1.0f)
        for (int i = 0; i < n_keep; ++i) x[i] *= scale;
    if (p.smooth_factor > 0.0f) {
        const float h = x[0];
        const float kq = (3.0f - p.smooth_curve) * 0.5f, sq = (p.smooth_curve - 1.0f) * 0.5f;
        for (int i = 0; i < n_keep; ++i) {
            const float d = x[i] - h;
            x[i] = -(kq * p.smooth_factor * d * d) + (sq * p.smooth_factor * d * d * d) + h;
        }
    }
}


/// /// **THE TAIL ON ONE WARP.**  `sel_ids` / `sel_logit` (shared, `k` entries) are the top_k list in selection order;
/// /// the 32 lanes of one warp call this and lane 0 writes `out[t]`.  The tail's doubles run on one warp (FP64 issues
/// /// at a small fraction of FP32): the lanes share the `exp`s (one per entry, into `ex`) and then the quotients, and
/// /// lane 0 alone runs the two ORDERED sums and the two cumulative scans: the same `exp` of the same argument, the
/// /// sums in the same order, `cum += e / sum` with the same correctly rounded quotient.  (`n_keep == 0`, reachable
/// /// only with min_p > 1, which the callers clamp, reads `sel_ids[0]`.)
/// /// `qprob` (optional): for t < nq, qprob[t] <- the final probability of token query[t] (0 outside the kept list),
/// /// written after the pick, which it does not touch.
template <bool kProb = false>
__device__ void sampled_tail_warp(int* sel_ids, float* sel_logit, int k, const SamplerParams& p, int t,
                                  int* __restrict__ out, double* ex, float* prob_out = nullptr,
                                  const int* query = nullptr, int nq = 0, float* qprob = nullptr) {
    const int lane = (int) (threadIdx.x & 31);
    int n_keep = tail_list_filters(sel_logit, sel_ids, k, k, p, ex);
    if (p.top_p < 1.0f) {
        float mx = sel_logit[0];
        for (int i = 1; i < n_keep; ++i) mx = fmaxf(mx, sel_logit[i]);
        for (int i = lane; i < n_keep; ++i) ex[i] = exp((double) sel_logit[i] - (double) mx);
        __syncwarp();
        double sum = 0.0;
        if (lane == 0)
            for (int i = 0; i < n_keep; ++i) sum += ex[i];
        sum = __shfl_sync(kFullMask, sum, 0);
        __syncwarp();
        for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
        __syncwarp();
        int cut = k;
        if (lane == 0) {
            double cum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if (cum >= (double) p.top_p) { cut = i + 1; break; }
            }
        }
        cut = __shfl_sync(kFullMask, cut, 0);
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut < n_keep ? cut : n_keep;
        __syncwarp();                            // `ex` is written again below
    }
   // min_p on top_p's survivors (every lane, the same float arithmetic)
    if (p.min_p > 0.0f) {
        const float thresh = sel_logit[0] + logf(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[i] < thresh) { n_keep = i; break; }
    }
    tail_temp_stage(sel_logit, n_keep, p, ex);          // koboldcpp's xtc reads the temperatures' probabilities
    n_keep = tail_xtc(sel_logit, sel_ids, n_keep, p, t, ex);
    if (p.top_ids != nullptr)
        for (int i = lane; i < p.n_top; i += 32) p.top_ids[(size_t) t * p.n_top + i] = i < n_keep ? sel_ids[i] : -1;
    // one Philox draw over the transformed survivors
    float smx = sel_logit[0];
    for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, sel_logit[i]);
    for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) sel_logit[i] - (double) smx);
    __syncwarp();
    double sum = 0.0;
    if (lane == 0)
        for (int i = 0; i < n_keep; ++i) sum += ex[i];
    sum = __shfl_sync(kFullMask, sum, 0);
    __syncwarp();
    for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
    __syncwarp();
    if (lane == 0) {
        const float u = philox_uniform(p.seed, row_counter(p, t));
        double cum = 0.0;
        int pi = n_keep > 0 ? n_keep - 1 : 0;
        int pick = sel_ids[pi];
        for (int i = 0; i < n_keep; ++i) {
            cum += ex[i];
            if ((double) u < cum) { pick = sel_ids[i]; pi = i; break; }
        }
        if (t < p.n_drawn && n_keep > 0) {
            pick = drawn_pick(sel_ids, [&](int i) { return ex[i]; }, n_keep, p, t, pick);
            for (int i = 0; i < n_keep; ++i)
                if (sel_ids[i] == pick) { pi = i; break; }
        }
        out[t] = pick;
        if constexpr (kProb) *prob_out = n_keep > 0 ? (float) ex[pi] : 1.0f;
        if (qprob != nullptr && t < nq) {
            const int q = query[t];
            float pq = 0.0f;
            for (int i = 0; i < n_keep; ++i)
                if (sel_ids[i] == q) { pq = (float) ex[i]; break; }
            if (n_keep == 0 && sel_ids[0] == q) pq = 1.0f;
            qprob[t] = pq;
        }
    }
}

__global__ void __launch_bounds__(1024)
sampler_one_block_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history,
                         int history_len, const SamplerParams p, int* __restrict__ out,
                         const int* __restrict__ query, int nq, float* __restrict__ qprob) {
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;

   // the penalty window and its membership bitmap
    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;          // the window is the TAIL
    }
    extern __shared__ unsigned int penal_bits[];
    const int bits_words = (int) ((n_vocab + 31) / 32);
    const bool use_bits = hrow != nullptr && hlen > 0 && bits_words > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < bits_words; w += blockDim.x) penal_bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x)
            if (hrow[i] >= 0 && hrow[i] < n_vocab)   // an id outside the vocabulary is never a candidate
                atomicOr(&penal_bits[hrow[i] >> 5], 1u << (hrow[i] & 31));
        __syncthreads();
    }
    auto hit_count = [&](int v) -> int {
        if (!use_bits || !(penal_bits[v >> 5] & (1u << (v & 31)))) return 0;
        return history_count(hrow, hlen, v);
    };

    const int k = sampled_k(p.top_k, n_vocab);
    if (k > kSelMax) __trap();   // a longer list is the wide path's (sample_tokens_impl)
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ double ex[kSelMax];
    __shared__ float sv[32];
    __shared__ int si[32];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    float prev_v = __int_as_float(0x7f800000);   // +inf and id -1: round 0 takes every logit
    int prev_i = -1;
    for (int i = 0; i < k; ++i) {
        float bv = __int_as_float(0xff800000);   // -inf
        int best = n_vocab;
        for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
            if (!token_allowed(p, v)) continue;
            const float s = apply_penalties(p.logit_bias ? l[v] + p.logit_bias[v] : l[v], hit_count(v), p);
            if ((s < prev_v || (s == prev_v && v > prev_i)) && s > bv) { bv = s; best = v; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, best, off);
            if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = best; }
        __syncthreads();
        if (warp == 0) {
            const int nw = (int) ((blockDim.x + 31) >> 5);
            float wv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
            int wi = lane < nw ? si[lane] : n_vocab;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                const int oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) { sel_ids[i] = (wi < n_vocab) ? wi : 0; sel_logit[i] = wv; }
        }
        __syncthreads();
        // An empty round leaves (-inf, 0): nothing comes after it, as nothing was left untaken.
        prev_v = sel_logit[i];
        prev_i = sel_ids[i];
    }
    if (warp != 0) return;
    sampled_tail_warp(sel_ids, sel_logit, k, p, t, out, ex, nullptr, query, nq, qprob);
}
// ---- THE SPLIT top_k.  The one-block kernel keeps a row on ONE SM and walks its logits k times.  Here a warp keeps the
// top_k of 1,024 logits held in registers, four warps make a block of 4,096 logits that merges their lists, and a row
// is 61 such blocks over the whole GPU; one warp per row then merges the 61 lists and runs the tail.  Exact, because
// the first k of a union are within the first k of each part and a merge of ordered lists is ordered - the selection
// order being a strict total order (above).
constexpr int kSplitPerLane = 32;                               // logits per lane, in registers
constexpr int kSplitWarpSpan = 32 * kSplitPerLane;              // 1,024 logits per warp
constexpr int kSplitWarps = 4;
constexpr int kSplitBlockSpan = kSplitWarps * kSplitWarpSpan;   // 4,096 logits per block
constexpr int kSplitMaxBlocks = 64;                             // lists the merge holds: n_vocab <= 262,144
constexpr int kSplitMaxRows = 256;                             // rows per split launch (the scratch's bound: a batch verify window)

/// Merge `nl` (<= 64) lists of `k` candidates - list L at `lists[L * stride]`, each in the selection order and
/// padded with sentinels - into their first `k`: `sink(i, value, id)` runs in every lane for i = 0..k-1 with the
/// same pair.  Lane owns lists `lane` and `lane + 32`; a round takes the first of all heads and advances the list
/// it came from.  An id is in one list at most (the lists cover disjoint logits), so exactly one head matches.
template <typename Sink>
__device__ __forceinline__ void warp_merge_lists(const int2* lists, int nl, int stride, int k, int n_vocab,
                                                 Sink&& sink) {
    const int lane = (int) (threadIdx.x & 31);
    float hv[2];
    int hi[2], pos[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int L = lane + 32 * m;
        pos[m] = 0;
        hv[m] = __int_as_float(0xff800000);
        hi[m] = n_vocab;
        if (L < nl) {
            const int2 c = lists[(size_t) L * stride];
            hi[m] = c.x;
            hv[m] = __int_as_float(c.y);
        }
    }
    for (int i = 0; i < k; ++i) {
        float bv = hv[0];
        int bi = hi[0];
        take_first(bv, bi, hv[1], hi[1]);
        warp_first(bv, bi);
        sink(i, bv, bi);
        if (bi < n_vocab) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                if (hi[m] != bi) continue;
                if (++pos[m] < k) {
                    const int2 c = lists[(size_t) (lane + 32 * m) * stride + pos[m]];
                    hi[m] = c.x;
                    hv[m] = __int_as_float(c.y);
                } else {
                    hi[m] = n_vocab;
                    hv[m] = __int_as_float(0xff800000);
                }
            }
        }
    }
}

/// **SPLIT STAGE 1: THE top_k OF EACH 4,096-LOGIT BLOCK.**  Grid (blocks per row, rows), 128 threads.  Each warp
/// loads its 1,024 penalised logits once into registers (lane + 32 j: every load is one coalesced 128-byte line)
/// and runs `k` warp-argmax rounds over them with the threshold of `sampler_one_block_kernel` - no shared memory
/// and no block barrier per round.  Warp 0 then merges the four warp lists into the block's list in `cand`
/// (row-major: row t, block b, entry i at `(t * n_blocks + b) * k + i`, as (id, value bits)).
__global__ void __launch_bounds__(kSplitWarps * 32)
sampler_split_part_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history,
                          int history_len, const SamplerParams p, int k, int n_blocks, int2* __restrict__ cand) {
    const int t = blockIdx.y;
    const float* l = logits + (size_t) t * n_vocab;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blo = (int) blockIdx.x * kSplitBlockSpan;

    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;          // the window is the TAIL
    }
    // The membership bitmap of THIS BLOCK'S 4,096 logits (512 bytes, not the vocabulary's 31 KB): the same test,
    // and a hit pays the same exact count over the whole window.
    __shared__ unsigned int bits[kSplitBlockSpan / 32];
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < kSplitBlockSpan / 32; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x) {
            const int h = hrow[i];
            if (h >= 0 && h < n_vocab && h >= blo && h - blo < kSplitBlockSpan)
                atomicOr(&bits[(h - blo) >> 5], 1u << ((h - blo) & 31));
        }
        __syncthreads();
    }

    // This warp's logits, penalised: `apply_penalties` with a zero count returns the logit unchanged, so only the
    // bitmap's hits go through it.  Past the vocabulary: -inf, which no round picks.
    const int lo = blo + warp * kSplitWarpSpan;
    float s[kSplitPerLane];
#pragma unroll
    for (int j = 0; j < kSplitPerLane; ++j) {
        const int v = lo + 32 * j + lane;
        s[j] = v < n_vocab ? masked_logit(l, v, p) : __int_as_float(0xff800000);
    }
    if (use_bits) {
#pragma unroll
        for (int j = 0; j < kSplitPerLane; ++j) {
            const int v = lo + 32 * j + lane, b = v - blo;
            if (v < n_vocab && (bits[b >> 5] & (1u << (b & 31))) && token_allowed(p, v))
                s[j] = apply_penalties(s[j], history_count(hrow, hlen, v), p);
        }
    }

    __shared__ int2 wl[kSplitWarps][kSelMax];
    float prev_v = __int_as_float(0x7f800000);   // +inf and id -1: round 0 takes every logit
    int prev_i = -1;
    int i = 0;
    for (; i < k; ++i) {
        // two chains (even and odd j), each walked in ascending id with a strict `>`, so each keeps its first in
        // the order; `take_first` then orders the two
        float b0 = __int_as_float(0xff800000), b1 = __int_as_float(0xff800000);
        int i0 = n_vocab, i1 = n_vocab;
#pragma unroll
        for (int j = 0; j < kSplitPerLane; j += 2) {
            const int v0 = lo + 32 * j + lane, v1 = v0 + 32;
            const float x0 = s[j], x1 = s[j + 1];
            if ((x0 < prev_v || (x0 == prev_v && v0 > prev_i)) && x0 > b0) { b0 = x0; i0 = v0; }
            if ((x1 < prev_v || (x1 == prev_v && v1 > prev_i)) && x1 > b1) { b1 = x1; i1 = v1; }
        }
        take_first(b0, i0, b1, i1);
        warp_first(b0, i0);
        if (i0 >= n_vocab) break;                // the same in every lane: nothing left in these 1,024 logits
        if (lane == 0) wl[warp][i] = make_int2(i0, __float_as_int(b0));
        prev_v = b0;
        prev_i = i0;
    }
    for (int r = i + lane; r < k; r += 32) wl[warp][r] = make_int2(n_vocab, (int) 0xff800000u);   // sentinels
    __syncthreads();
    if (warp == 0) {
        int2* dst = cand + ((size_t) t * n_blocks + blockIdx.x) * k;
        warp_merge_lists(&wl[0][0], kSplitWarps, kSelMax, k, n_vocab, [&](int r, float v, int id) {
            if (lane == 0) dst[r] = make_int2(id, __float_as_int(v));
        });
    }
}

/// **SPLIT STAGE 2: ONE WARP PER ROW MERGES THE BLOCK LISTS, THEN RUNS THE TAIL.**  The row's lists (at most 64 x
/// 64 entries, 32 KB) are copied to shared memory, merged into the row's top_k list, and `sampled_tail_warp` picks.
__global__ void __launch_bounds__(32)
sampler_split_merge_kernel(const int2* __restrict__ cand, int n_blocks, int n_vocab, const SamplerParams p, int k,
                           int* __restrict__ out, const int* __restrict__ query, int nq, float* __restrict__ qprob) {
    const int t = blockIdx.x;
    const int lane = (int) threadIdx.x;
    __shared__ int2 lists[kSplitMaxBlocks * kSelMax];
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ double ex[kSelMax];
    const int2* src = cand + (size_t) t * n_blocks * k;
    for (int e = lane; e < n_blocks * k; e += 32) lists[e] = src[e];
    __syncwarp();
    warp_merge_lists(lists, n_blocks, k, k, n_vocab, [&](int i, float v, int id) {
        if (lane == 0) { sel_ids[i] = id < n_vocab ? id : 0; sel_logit[i] = v; }
    });
    __syncwarp();
    sampled_tail_warp(sel_ids, sel_logit, k, p, t, out, ex, nullptr, query, nq, qprob);
}

/// **THE SPLIT IN ONE LAUNCH.**  Grid (blocks per row, rows), `kWarps` warps of `kPer` logits per lane: each block
/// keeps the top_k of its `kWarps * 32 * kPer` logits exactly as `sampler_split_part_kernel` does (the selection
/// order is a strict total order, so a block's list does not depend on how its logits are cut among warps), writes it
/// to `cand`, and counts itself done in `done[t]`.  The row's last block to finish resets the counter, merges the
/// row's lists in block order and runs the tail, as `sampler_split_merge_kernel` does: the same lists, the same merge,
/// the same tail, so the same token and the same probabilities, bit for bit.
template <int kPer, int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
sampler_fused_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history, int history_len,
                     const SamplerParams p, int k, int n_blocks, int2* __restrict__ cand, unsigned* __restrict__ done,
                     int* __restrict__ out, const int* __restrict__ query, int nq, float* __restrict__ qprob) {
    constexpr int kWarpSpan = 32 * kPer;
    constexpr int kBlockSpan = kWarps * kWarpSpan;
    const int t = blockIdx.y;
    const float* l = logits + (size_t) t * n_vocab;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blo = (int) blockIdx.x * kBlockSpan;

    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;          // the window is the TAIL
    }
    __shared__ unsigned int bits[kBlockSpan / 32];
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < kBlockSpan / 32; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x) {
            const int h = hrow[i];
            if (h >= 0 && h < n_vocab && h >= blo && h - blo < kBlockSpan)
                atomicOr(&bits[(h - blo) >> 5], 1u << ((h - blo) & 31));
        }
        __syncthreads();
    }

    const int lo = blo + warp * kWarpSpan;
    float s[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int v = lo + 32 * j + lane;
        s[j] = v < n_vocab ? masked_logit(l, v, p) : __int_as_float(0xff800000);
    }
    if (use_bits) {
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int v = lo + 32 * j + lane, b = v - blo;
            if (v < n_vocab && (bits[b >> 5] & (1u << (b & 31))) && token_allowed(p, v))
                s[j] = apply_penalties(s[j], history_count(hrow, hlen, v), p);
        }
    }

    __shared__ int2 wl[kWarps][kSelMax];
    __shared__ int2 lists[kSplitMaxBlocks * kSelMax];
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ double ex[kSelMax];
    __shared__ int last;
    float prev_v = __int_as_float(0x7f800000);   // +inf and id -1: round 0 takes every logit
    int prev_i = -1;
    int i = 0;
    for (; i < k; ++i) {
        float b0 = __int_as_float(0xff800000), b1 = __int_as_float(0xff800000);
        int i0 = n_vocab, i1 = n_vocab;
#pragma unroll
        for (int j = 0; j < kPer; j += 2) {
            const int v0 = lo + 32 * j + lane, v1 = v0 + 32;
            const float x0 = s[j], x1 = s[j + 1];
            if ((x0 < prev_v || (x0 == prev_v && v0 > prev_i)) && x0 > b0) { b0 = x0; i0 = v0; }
            if ((x1 < prev_v || (x1 == prev_v && v1 > prev_i)) && x1 > b1) { b1 = x1; i1 = v1; }
        }
        take_first(b0, i0, b1, i1);
        warp_first(b0, i0);
        if (i0 >= n_vocab) break;
        if (lane == 0) wl[warp][i] = make_int2(i0, __float_as_int(b0));
        prev_v = b0;
        prev_i = i0;
    }
    for (int r = i + lane; r < k; r += 32) wl[warp][r] = make_int2(n_vocab, (int) 0xff800000u);   // sentinels
    __syncthreads();
    if (warp == 0) {
        int2* dst = cand + ((size_t) t * n_blocks + blockIdx.x) * k;
        warp_merge_lists(&wl[0][0], kWarps, kSelMax, k, n_vocab, [&](int r, float v, int id) {
            if (lane == 0) dst[r] = make_int2(id, __float_as_int(v));
        });
        __threadfence();                     // the list is visible device-wide before the count that publishes it
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned prior = atomicAdd(&done[t], 1u);
        last = prior == (unsigned) (n_blocks - 1);
        if (last) done[t] = 0u;              // every block of the row has counted: ready for the next launch
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    // the whole block stages the row's lists, so the L2 reads overlap instead of queueing on one warp
    const int2* src = cand + (size_t) t * n_blocks * k;
    for (int e = threadIdx.x; e < n_blocks * k; e += blockDim.x) lists[e] = __ldcg(src + e);
    __syncthreads();
    if (warp != 0) return;
    warp_merge_lists(lists, n_blocks, k, k, n_vocab, [&](int r, float v, int id) {
        if (lane == 0) { sel_ids[r] = id < n_vocab ? id : 0; sel_logit[r] = v; }
    });
    __syncwarp();
    sampled_tail_warp(sel_ids, sel_logit, k, p, t, out, ex, nullptr, query, nq, qprob);
}

// ---- THE SORTED SPLIT (top_k <= 32).  The same first k of the selection order, found with bitonic networks instead of
// k argmax rounds: a pair (value, id) that no round could pick (-inf, NaN) becomes the sentinel (-inf, n_vocab), which
// is what a round that finds nothing yields; every other pair sorts by the selection order.  The order is strict on
// the selectable pairs and every sentinel is the same pair, so each network's output is exactly the ordered list.
constexpr int kSortSpan = 32;                         // entries per sorted list (one per lane)
constexpr int kSortPer = 8;                           // logits per lane
constexpr int kSortWarps = 16;
constexpr int kSortBlockSpan = kSortWarps * 32 * kSortPer;   // 4,096: the split's block span

struct Cand {
    float v;
    int id;
};

// branch-free: a short-circuit `||` compiles to a divergent branch around every compare-exchange
__device__ __forceinline__ bool cand_first(const Cand& a, const Cand& b) {
    return (a.v > b.v) | ((a.v == b.v) & (a.id < b.id));
}

__device__ __forceinline__ Cand cand_shfl_xor(const Cand& c, int m) {
    return {__shfl_xor_sync(kFullMask, c.v, m), __shfl_xor_sync(kFullMask, c.id, m)};
}

// one compare-exchange step against the lane `stride` away: the lane keeps the first of the pair when `keep_first`
__device__ __forceinline__ Cand cand_exchange(const Cand& c, int stride, bool keep_first) {
    const Cand o = cand_shfl_xor(c, stride);
    return (cand_first(o, c) == keep_first) ? o : c;
}

// the warp's 32 pairs (one per lane) sorted in the selection order: lane i holds the i-th
__device__ __forceinline__ Cand warp_sort32(Cand c) {
    const int lane = (int) (threadIdx.x & 31);
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const bool lower = (lane & stride) == 0;
            const bool up = size == 32 || (lane & size) == 0;
            c = cand_exchange(c, stride, lower == up);
        }
    }
    return c;
}

// the first 32 of two sorted lists, sorted: the first of a[i] and b[31 - i] keeps the union's first 32 as a bitonic
// sequence, which the half-cleaners then sort
__device__ __forceinline__ Cand warp_merge32(const Cand& a, const Cand& b) {
    const int lane = (int) (threadIdx.x & 31);
    const Cand rb = {__shfl_sync(kFullMask, b.v, 31 - lane), __shfl_sync(kFullMask, b.id, 31 - lane)};
    Cand c = cand_first(rb, a) ? rb : a;
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) c = cand_exchange(c, stride, (lane & stride) == 0);
    return c;
}

// the first 32 of `n` (a power of two, <= 16) sorted lists, by a tree of merges
template <int n>
__device__ __forceinline__ Cand warp_merge_tree(Cand (&c)[n]) {
#pragma unroll
    for (int w = 1; w < n; w <<= 1) {
#pragma unroll
        for (int i = 0; i + w < n; i += 2 * w) c[i] = warp_merge32(c[i], c[i + w]);
    }
    return c[0];
}

// The two warps of `sampled_tail_pair`, and the 64 threads of its named barrier.
//
// `barrier.sync`, NOT `bar.sync`: PTX defines `bar.sync` as `barrier.sync.aligned`, which requires every thread of a
// warp to execute the same barrier instruction together.  The lanes reach this barrier straight from per-lane work
// (the `top_ids` loop, lane 0's `ordered_scan`), and nothing reconverges them first; compute-sanitizer's synccheck
// reports lanes of warp 0 arriving apart.  The non-aligned form is defined for divergent lanes and orders memory
// the same way.
constexpr int kTailBarrier = 1;
__device__ __forceinline__ void tail_pair_sync() { asm volatile("barrier.sync %0, 64;" ::"n"(kTailBarrier) : "memory"); }

struct TailShared {
    double e1[kSortSpan];                    // top_p's terms, then its quotients
    double e2[kSortSpan];                    // the temperature pass's terms, then its quotients
    double pre2[kSortSpan];                  // the ordered prefix sums of e2
    float x[kSortSpan];
    int id[kSortSpan];
    int nk;                                  // the list stage's survivors (warp 0 -> warp 1)
};

// the warp's 32 values sorted, largest first (values only: no NaN reaches here)
__device__ __forceinline__ float warp_sort32_values(float v) {
    const int lane = (int) (threadIdx.x & 31);
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float o = __shfl_xor_sync(kFullMask, v, stride);
            const bool keep_max = ((lane & stride) == 0) == (size == 32 || (lane & size) == 0);
            v = keep_max ? fmaxf(v, o) : fminf(v, o);
        }
    }
    return v;
}

__device__ __forceinline__ bool cand_live(const Cand& c, float tau) {
    return (c.v >= tau) & (c.v > __int_as_float(0xff800000));
}

/// The warp's first k (k <= 32) of its 8 x 32 pairs, sorted, one per lane; the entries past k are sorted too but may
/// leave pairs out, which no caller reads (the first k of a union are within the first k of each part).  With the
/// lane maxima sorted, the smallest j whose maximum has at least k live pairs at or above it bounds the warp's k-th
/// value from below, so the first k are among the pairs at or above it: when at most 32 are, one sort of them is the
/// answer; otherwise each set of 32 is sorted and the sets are merged.
__device__ __forceinline__ Cand warp_first_k(Cand (&c)[kSortPer], int k, int n_vocab, Cand* buf) {
    const int lane = (int) (threadIdx.x & 31);
    float m = c[0].v;
#pragma unroll
    for (int j = 1; j < kSortPer; ++j) m = fmaxf(m, c[j].v);
    const float sm = warp_sort32_values(m);
    auto live_count = [&](float tau) {
        int n = 0;
#pragma unroll
        for (int j = 0; j < kSortPer; ++j) n += __popc(__ballot_sync(kFullMask, cand_live(c[j], tau)));
        return n;
    };
    int lo = 0, hi = k - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (live_count(__shfl_sync(kFullMask, sm, mid)) >= k) hi = mid;
        else lo = mid + 1;
    }
    const float tau = __shfl_sync(kFullMask, sm, lo);
    unsigned bal[kSortPer];
    int total = 0;
#pragma unroll
    for (int j = 0; j < kSortPer; ++j) {
        bal[j] = __ballot_sync(kFullMask, cand_live(c[j], tau));
        total += __popc(bal[j]);
    }
    if (total <= kSortSpan) {
        const unsigned below = (1u << lane) - 1u;
        if (lane >= total) buf[lane] = Cand{__int_as_float(0xff800000), n_vocab};
        int base = 0;
#pragma unroll
        for (int j = 0; j < kSortPer; ++j) {
            if ((bal[j] >> lane) & 1u) buf[base + __popc(bal[j] & below)] = c[j];
            base += __popc(bal[j]);
        }
        __syncwarp();
        const Cand r = buf[lane];
        __syncwarp();
        return warp_sort32(r);
    }
#pragma unroll
    for (int j = 0; j < kSortPer; ++j) c[j] = warp_sort32(c[j]);
    return warp_merge_tree(c);
}

// The ordered running sum acc_i = (..((0 + a[0]) + a[1]) ..) + a[i] over i < n (n <= 32), each term added in turn:
// `at(i, acc_i)` sees every value, and a true return stops the scan after it.  The terms are read eight at a time
// ahead of the adds, so the adds wait only on each other.
template <typename At>
__device__ __forceinline__ void ordered_scan(const double* a, int n, At&& at) {
    double acc = 0.0;
#pragma unroll
    for (int c = 0; c < kSortSpan; c += 8) {
        if (c >= n) break;
        double v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = a[c + j];
        bool stop = false;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (c + j < n) {
                acc += v[j];
                stop |= at(c + j, acc);
            }
        if (stop) break;
    }
}

/// **THE TAIL ON TWO WARPS** (k <= 32): the sorted list's first 32 entries are in `ts.x` / `ts.id` (the ids mapped as
/// `sampled_tail_warp` reads them), and warps 0 and 1 of the block call this.  The arithmetic is
/// `sampled_tail_warp`'s, value for value: the same list filters, the same `exp` arguments, every ordered sum and
/// cumulative scan in the same order (on lane 0 of warp 0), the same correctly rounded quotients.  Only where the
/// work waits changes: warp 0 alone runs the list filters, top_p, min_p, the temperature stage and xtc (the
/// transformed survivors land in ts.x), publishes n_keep in ts.nk, and warp 1 then runs the temperature pass's
/// `exp`s and its ordered prefix sums over the survivors before the pick.
__device__ void sampled_tail_pair(TailShared& ts, int k, const SamplerParams& p, int t, int* __restrict__ out,
                                  const int* query, int nq, float* qprob) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const bool mine = lane < k;
    if (warp == 1) {
        tail_pair_sync();                    // warp 0's list stage
        const int nk = ts.nk;
        if (nk > 0) {
            float mx = ts.x[0];
            for (int i = 1; i < nk; ++i) mx = fmaxf(mx, ts.x[i]);
            if (lane < nk) ts.e2[lane] = exp((double) ts.x[lane] - (double) mx);
            __syncwarp();
            if (lane == 0) ordered_scan(ts.e2, nk, [&](int i, double acc) { ts.pre2[i] = acc; return false; });
        }
        tail_pair_sync();
        return;
    }
    int n_keep = tail_list_filters(ts.x, ts.id, k, k, p, ts.e1);
    if (p.top_p < 1.0f) {
        float mx = ts.x[0];
        for (int i = 1; i < n_keep; ++i) mx = fmaxf(mx, ts.x[i]);
        if (mine) ts.e1[lane] = exp((double) ts.x[lane] - (double) mx);
        __syncwarp();
        double sum = 0.0;
        if (lane == 0) ordered_scan(ts.e1, n_keep, [&](int, double acc) { sum = acc; return false; });
        sum = __shfl_sync(kFullMask, sum, 0);
        if (mine) ts.e1[lane] = ts.e1[lane] / sum;
        __syncwarp();
        int cut = k;
        if (lane == 0)
            ordered_scan(ts.e1, n_keep, [&](int i, double cum) {
                if (cut == k && cum >= (double) p.top_p) cut = i + 1;
                return cut != k;
            });
        cut = __shfl_sync(kFullMask, cut, 0);
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut < n_keep ? cut : n_keep;
    }
    if (p.min_p > 0.0f) {
        const float thresh = ts.x[0] + logf(p.min_p);
        const unsigned below = __ballot_sync(kFullMask, mine && lane < n_keep && ts.x[lane] < thresh);
        const int first = below ? __ffs(below) - 1 : k;
        if (first < n_keep) n_keep = first;
    }
    tail_temp_stage(ts.x, n_keep, p, ts.e1);            // koboldcpp's xtc reads the temperature's probabilities
    n_keep = tail_xtc(ts.x, ts.id, n_keep, p, t, ts.e1);
    if (p.top_ids != nullptr)
        for (int i = lane; i < p.n_top; i += 32) p.top_ids[(size_t) t * p.n_top + i] = i < n_keep ? ts.id[i] : -1;
    ts.nk = n_keep;
    tail_pair_sync();                        // release warp 1: it computes e2/pre2 over the transformed survivors
    tail_pair_sync();                        // and re-joins us when they are written (both warps arrive twice)
    const double sum2 = n_keep > 0 ? ts.pre2[n_keep - 1] : 0.0;
    if (lane < n_keep) ts.e2[lane] = ts.e2[lane] / sum2;
    __syncwarp();
    if (lane == 0) {
        const float u = philox_uniform(p.seed, row_counter(p, t));
        int pi = n_keep > 0 ? n_keep - 1 : 0;
        bool found = false;
        ordered_scan(ts.e2, n_keep, [&](int i, double cum) {
            if (!found && (double) u < cum) { pi = i; found = true; }
            return found;
        });
        out[t] = t < p.n_drawn && n_keep > 0 ? drawn_pick(ts.id, [&](int i) { return ts.e2[i]; }, n_keep, p, t, ts.id[pi])
                                              : ts.id[pi];
        if (qprob != nullptr && t < nq) {
            const int q = query[t];
            float pq = 0.0f;
            for (int i = 0; i < n_keep; ++i)
                if (ts.id[i] == q) { pq = (float) ts.e2[i]; break; }
            if (n_keep == 0 && ts.id[0] == q) pq = 1.0f;
            qprob[t] = pq;
        }
    }
}

/// **THE SORTED SPLIT IN ONE LAUNCH.**  Grid (blocks per row, rows), 16 warps.  Each warp finds the first k of its
/// 256 penalised logits (`warp_first_k`), warp 0 merges the 16 warp lists into the block's and writes it to `cand`
/// (32 entries per block).  The row's last block (counted in `done[t]`, reset by it) merges the row's lists, 16 warps
/// four lists each and then warp 0 the 16 results, and runs the tail on two warps: the first k that
/// `sampler_split_merge_kernel` finds, so the same token and probabilities, bit for bit.
__global__ void __launch_bounds__(kSortWarps * 32)
sampler_sort_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history, int history_len,
                    const SamplerParams pv, int k, int n_blocks, int2* __restrict__ cand, unsigned* __restrict__ done,
                    int* __restrict__ out, const int* __restrict__ query, int nq, float* __restrict__ qprob,
                    const SamplerParams* __restrict__ prow = nullptr) {
    // Rows of one launch with a SamplerParams each (prow, a device array over the rows): row t is a one-row call of its
    // own, so its draw index, history and output are the one-row launch's (tl = 0, out + t).  A greedy row is not sampled
    // here; its slot is the caller's.
    const int t = blockIdx.y;
    const SamplerParams& p = prow != nullptr ? prow[t] : pv;
    if (prow != nullptr) {
        if (p.greedy || p.temperature <= 0.0f) return;
        k = sampled_k(p.top_k, n_vocab);
        out += t;
    }
    const int tl = prow != nullptr ? 0 : t;
    const float* l = logits + (size_t) t * n_vocab;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blo = (int) blockIdx.x * kSortBlockSpan;

    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;          // the window is the TAIL
    }
    __shared__ unsigned int bits[kSortBlockSpan / 32];
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < kSortBlockSpan / 32; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x) {
            const int h = hrow[i];
            if (h >= 0 && h < n_vocab && h >= blo && h - blo < kSortBlockSpan)
                atomicOr(&bits[(h - blo) >> 5], 1u << ((h - blo) & 31));
        }
        __syncthreads();
    }

    const int lo = blo + warp * 32 * kSortPer;
    Cand c[kSortPer];
#pragma unroll
    for (int j = 0; j < kSortPer; ++j) {
        const int v = lo + 32 * j + lane;
        float s = v < n_vocab ? masked_logit(l, v, p) : __int_as_float(0xff800000);
        if (use_bits) {
            const int b = v - blo;
            if (v < n_vocab && (bits[b >> 5] & (1u << (b & 31))) && token_allowed(p, v)) s = apply_penalties(s, history_count(hrow, hlen, v), p);
        }
        c[j] = s > __int_as_float(0xff800000) ? Cand{s, v} : Cand{__int_as_float(0xff800000), n_vocab};
    }
    __shared__ Cand wl[kSortWarps][kSortSpan];
    __shared__ Cand lists[kSplitMaxBlocks * kSortSpan];
    __shared__ TailShared ts;
    __shared__ int last;
    wl[warp][lane] = warp_first_k(c, k, n_vocab, wl[warp]);
    __syncthreads();
    if (warp == 0) {
        Cand w[kSortWarps];
#pragma unroll
        for (int i = 0; i < kSortWarps; ++i) w[i] = wl[i][lane];
        const Cand b = warp_merge_tree(w);
        cand[((size_t) t * n_blocks + blockIdx.x) * kSortSpan + lane] = make_int2(b.id, __float_as_int(b.v));
        __threadfence();                     // the list is visible device-wide before the count that publishes it
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned prior = atomicAdd(&done[t], 1u);
        last = prior == (unsigned) (n_blocks - 1);
        if (last) done[t] = 0u;              // every block of the row has counted: ready for the next launch
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int2* src = cand + (size_t) t * n_blocks * kSortSpan;
    for (int e = threadIdx.x; e < kSplitMaxBlocks * kSortSpan; e += blockDim.x) {
        const int2 x = e < n_blocks * kSortSpan ? __ldcg(src + e) : make_int2(n_vocab, (int) 0xff800000u);
        lists[e] = Cand{__int_as_float(x.y), x.x};
    }
    __syncthreads();
    {   // 64 lists: warp w merges lists 4w .. 4w + 3 into wl[w]
        Cand m[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) m[i] = lists[(warp * 4 + i) * kSortSpan + lane];
        wl[warp][lane] = warp_merge_tree(m);
    }
    __syncthreads();
    if (warp > 1) return;
    if (warp == 0) {
        Cand w[kSortWarps];
#pragma unroll
        for (int i = 0; i < kSortWarps; ++i) w[i] = wl[i][lane];
        const Cand r = warp_merge_tree(w);
        ts.x[lane] = r.v;
        ts.id[lane] = r.id < n_vocab ? r.id : 0;
    }
    tail_pair_sync();
    sampled_tail_pair(ts, k, p, tl, out, query, nq, qprob);
}

// A stream being captured into a graph must not reach `split_scratch` (cudaMalloc): it
// gets the one-block kernel, which needs no memory of its own.  The legacy stream cannot be captured.
bool stream_capturing(void* stream) {
    if (stream == nullptr) return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing((cudaStream_t) stream, &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return st != cudaStreamCaptureStatusNone;
}

// The split's block lists, one buffer per (device, stream): launches on one stream run in order, so a stream reuses
// its buffer with no sync, and two streams never share one.  Grown on demand (at least doubling, up to the size of
// `kSplitMaxRows` rows at the widest vocabulary), never shrunk.  A grown-out buffer is retired, not freed: a
// pointer handed out earlier (to another host thread on the same stream, say) may still be waiting for its launch,
// and freeing it would need a sync that proves nothing about that thread.  Doubling keeps a slot's retired buffers
// smaller than its live one, so a slot holds twice the cap at most.  nullptr
// when the memory cannot be had, and the caller falls back to the one-block kernel; a failed grow is remembered, so
// later calls of that size do not retry cudaMalloc each time.
int2* split_scratch(void* stream, size_t entries, unsigned** done) {
    struct Slot {
        int device;
        void* stream;
        int2* ptr;
        size_t entries;
        size_t failed;                       // the smallest size cudaMalloc refused (0: none)
        unsigned* done;                      // the one-launch split's per-row block counters, zero between launches
    };
    static std::mutex mu;
    static std::vector<Slot> slots;
    static std::vector<int2*> retired;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mu);
    Slot* slot = nullptr;
    for (Slot& s : slots)
        if (s.device == device && s.stream == stream) slot = &s;
    if (slot == nullptr) {
        slots.push_back({device, stream, nullptr, 0, 0, nullptr});
        slot = &slots.back();
    }
    if (slot->done == nullptr) {
        unsigned* d = nullptr;
        // zeroed in the stream's own order: a non-blocking stream does not wait for the legacy stream
        if (cudaMalloc(&d, kSplitMaxRows * sizeof(unsigned)) != cudaSuccess ||
            cudaMemsetAsync(d, 0, kSplitMaxRows * sizeof(unsigned), (cudaStream_t) stream) != cudaSuccess) {
            (void) cudaGetLastError();
            if (d != nullptr) cudaFree(d);
            return nullptr;
        }
        slot->done = d;
    }
    *done = slot->done;
    if (slot->entries >= entries) return slot->ptr;
    if (slot->failed != 0 && entries >= slot->failed) return nullptr;
    constexpr size_t kCap = (size_t) kSplitMaxRows * kSplitMaxBlocks * kSelMax;
    size_t want = 2 * slot->entries < kCap ? 2 * slot->entries : kCap;
    if (want < entries) want = entries;
    int2* ptr = nullptr;
    if (cudaMalloc(&ptr, want * sizeof(int2)) != cudaSuccess) {
        (void) cudaGetLastError();
        want = entries;
        if (cudaMalloc(&ptr, want * sizeof(int2)) != cudaSuccess) {
            (void) cudaGetLastError();
            slot->failed = entries;
            return nullptr;
        }
    }
    if (slot->ptr != nullptr) retired.push_back(slot->ptr);
    slot->ptr = ptr;
    slot->entries = want;
    return ptr;
}

// ---- THE WIDE PATH: a list longer than 64 entries (top_k 0 = the whole vocabulary).  A row's penalised logits become
// sort keys in the selection order, the ids their values, and a stable radix sort orders them: the key of a value is
// the complement of its order-preserving bit map, with -0 read as +0 (they compare equal, so a tie falls to the lower
// id, which the stable sort keeps) and NaN and -inf as -inf, the sentinel no round picks (its terms are 0).  Then the
// chain of `sampled_tail_warp` over the sorted list - top_p over the list's softmax, min_p, temperature over the kept
// prefix, one Philox draw at (seed, counter + row) - with the same exp arguments, its sums CHUNKED so that every SM
// takes a part: chunk c of a length n is [c C, (c + 1) C), C = ceil(n / 1024), summed in order by one thread; the
// chunk sums are combined by a fixed tree (an inclusive scan of 32 per warp, shuffles up by 1, 2, 4, 8, 16, then the
// same over the 32 warp totals), and a cumulative value is its chunk's prefix plus its run in the chunk.  A crossing is
// tested against the threshold times the total (top_p: cum >= top_p S; the draw: u S < cum), so no quotient is formed
// per entry.  The same chain at every launch, so a seed replays its draws; sampler_parity's mirror runs the same order.
constexpr int kWideBlockSpan = 4096;   // logits per block of the key pass (its penalty bitmap: 512 bytes)
constexpr int kWideKeyThreads = 256;
constexpr int kWideChunks = 1024;      // chunks of a list's sums, each summed in order by one thread
constexpr int kWideTermChunks = 8;     // chunks one block of the terms pass takes: all its threads compute their terms
constexpr int kWideTermThreads = 256;
constexpr int kWideRows = 8;           // rows of one pass (their buffers); more rows take several passes

// a row's scan state between the wide path's launches
constexpr int kWideMaxQ = 64;
struct WideRow {
    double total1, total2;   // top_p's sum over the list, the temperature pass's over the kept prefix
    int cut, below;          // the first entry meeting top_p, the first under min_p's threshold (k: none)
    int n_keep, pick, qpos;  // the kept prefix, the first entry the draw meets, the query's place (INT_MAX: none)
    int dpos;                // the drafted token's place in the kept prefix (INT_MAX: none)
    int qpos_arr[kWideMaxQ]; // each proposal token's place in the kept prefix (-1: absent)
};

__device__ __forceinline__ unsigned wide_key(float x) {
    unsigned u = __float_as_uint(x);
    if (!(x > __int_as_float(0xff800000))) u = 0xff800000u;   // NaN and -inf: the sentinel
    else if (x == 0.0f) u = 0u;
    const unsigned asc = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ~asc;
}

__device__ __forceinline__ float wide_value(unsigned key) {
    const unsigned asc = ~key;
    return __uint_as_float((asc & 0x80000000u) ? (asc & 0x7fffffffu) : ~asc);
}

/// Each row's penalised logits as sort keys, and their ids: grid (blocks of 4,096 logits, rows), the penalties and the
/// bias as the split kernels apply them.  Block 0 of a row also clears its scan state.
__global__ void __launch_bounds__(kWideKeyThreads)
sampler_wide_keys_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history, int history_len,
                         const SamplerParams p, int k, unsigned* __restrict__ keys, int* __restrict__ ids,
                         WideRow* __restrict__ st) {
    const int t = blockIdx.y;
    const float* l = logits + (size_t) t * n_vocab;
    const int blo = (int) blockIdx.x * kWideBlockSpan;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        st[t].total1 = 0.0;
        st[t].total2 = 0.0;
        st[t].cut = k;
        st[t].below = k;
        st[t].n_keep = k;
        st[t].pick = INT_MAX;
        st[t].qpos = INT_MAX;
        st[t].dpos = INT_MAX;
    }
    if (blockIdx.x == 0 && threadIdx.x < kWideMaxQ) st[t].qpos_arr[threadIdx.x] = -1;
    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;          // the window is the TAIL
    }
    __shared__ unsigned int bits[kWideBlockSpan / 32];
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < kWideBlockSpan / 32; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < hlen; i += blockDim.x) {
            const int h = hrow[i];
            if (h >= 0 && h < n_vocab && h >= blo && h - blo < kWideBlockSpan)
                atomicOr(&bits[(h - blo) >> 5], 1u << ((h - blo) & 31));
        }
        __syncthreads();
    }
    unsigned* kr = keys + (size_t) t * n_vocab;
    int* ir = ids + (size_t) t * n_vocab;
    for (int b = threadIdx.x; b < kWideBlockSpan && blo + b < n_vocab; b += blockDim.x) {
        const int v = blo + b;
        float s = masked_logit(l, v, p);
        if (use_bits && (bits[b >> 5] & (1u << (b & 31))) && token_allowed(p, v)) s = apply_penalties(s, history_count(hrow, hlen, v), p);
        kr[v] = wide_key(s);
        ir[v] = v;
    }
}

__device__ __forceinline__ int wide_kept(const WideRow& r, int k, int min_keep) {
    int cut = r.cut < k ? r.cut + 1 : k;
    if (cut < min_keep) cut = min_keep < k ? min_keep : k;
    return cut < r.below ? cut : r.below;
}

/// One pass's terms and chunk sums: grid (kWideChunks / kWideTermChunks, rows) x kWideTermThreads, block b the chunks
/// b * kWideTermChunks.. of the pass's length (pass 1: the list, k; pass 2: the kept prefix).  The block's threads compute
/// the terms of those chunks' entries together; then one thread per chunk sums its terms in order.  Pass 1 holds
/// exp(x - x0), pass 2 exp(x / T - x0 / T); pass 2's block 0 records the kept prefix.
__global__ void __launch_bounds__(kWideTermThreads)
sampler_wide_terms_kernel(const unsigned* __restrict__ keys, int n_vocab, int k, const SamplerParams p, int pass,
                          double* __restrict__ e, double* __restrict__ part, WideRow* __restrict__ st) {
    const int t = blockIdx.y, c0 = (int) blockIdx.x * kWideTermChunks;
    const unsigned* kr = keys + (size_t) t * n_vocab;
    double* er = e + (size_t) t * n_vocab;
    const float x0 = wide_value(kr[0]);
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    const float smx = x0 * inv_t;            // the list is sorted: its first product is the largest
    const int n = pass == 1 ? k : wide_kept(st[t], k, p.min_keep);
    if (pass == 2 && c0 == 0 && threadIdx.x == 0) st[t].n_keep = n;
    const int C = (n + kWideChunks - 1) / kWideChunks;
    const int lo = min(n, c0 * C), hi = min(n, (c0 + kWideTermChunks) * C);
    for (int i = lo + (int) threadIdx.x; i < hi; i += kWideTermThreads) {
        const float x = wide_value(kr[i]);
        er[i] = pass == 1 ? exp((double) x - (double) x0) : exp((double) (x * inv_t) - (double) smx);
    }
    __syncthreads();
    if (threadIdx.x >= kWideTermChunks) return;
    const int c = c0 + (int) threadIdx.x;
    const int clo = min(n, c * C), chi = min(n, clo + C);
    double s = 0.0;
    for (int i = clo; i < chi; ++i) s += er[i];
    part[(size_t) t * kWideChunks + c] = s;
}

/// The chunk sums' fixed tree: grid (rows) x 1024 threads; each chunk's prefix (the chunk sums before it) into `pre`,
/// the total into the row's state.
__global__ void __launch_bounds__(kWideChunks)
sampler_wide_scan_kernel(const double* __restrict__ part, double* __restrict__ pre, int pass, WideRow* __restrict__ st) {
    __shared__ double warp_incl[32];
    const int t = blockIdx.x, c = (int) threadIdx.x, lane = c & 31, w = c >> 5;
    const double v = part[(size_t) t * kWideChunks + c];
    double incl = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const double o = __shfl_up_sync(kFullMask, incl, off);
        if (lane >= off) incl = incl + o;
    }
    const double lane_excl = __shfl_up_sync(kFullMask, incl, 1);
    if (lane == 31) warp_incl[w] = incl;
    __syncthreads();
    if (w == 0) {
        double x = warp_incl[lane];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const double o = __shfl_up_sync(kFullMask, x, off);
            if (lane >= off) x = x + o;
        }
        warp_incl[lane] = x;
    }
    __syncthreads();
    const double warp_excl = w > 0 ? warp_incl[w - 1] : 0.0;
    pre[(size_t) t * kWideChunks + c] = warp_excl + (lane > 0 ? lane_excl : 0.0);
    if (c == 0) {
        if (pass == 1) st[t].total1 = warp_incl[31];
        else st[t].total2 = warp_incl[31];
    }
}

/// One pass's search: grid (32, rows) x 32 threads over the same chunks as its terms.  Pass 1: the first entry whose
/// cumulative value reaches top_p S, and (min_p) the first entry under the threshold; pass 2: the first entry whose
/// cumulative value exceeds u S, and the query's place in the kept prefix.
__global__ void __launch_bounds__(32)
sampler_wide_search_kernel(const unsigned* __restrict__ keys, const int* __restrict__ ids, int n_vocab, int k,
                           const SamplerParams p, int pass, const double* __restrict__ e, const double* __restrict__ pre,
                           const int* __restrict__ query, int nq, WideRow* __restrict__ st) {
    const int t = blockIdx.y, c = (int) (blockIdx.x * 32 + threadIdx.x);
    const unsigned* kr = keys + (size_t) t * n_vocab;
    const double* er = e + (size_t) t * n_vocab;
    WideRow& r = st[t];
    const int n = pass == 1 ? k : r.n_keep;
    const int C = (n + kWideChunks - 1) / kWideChunks;
    const int lo = min(n, c * C), hi = min(n, lo + C);
    if (pass == 1) {
        if (p.min_p > 0.0f) {
            const float thresh = wide_value(kr[0]) + logf(p.min_p);
            for (int i = lo; i < hi; ++i)
                if (wide_value(kr[i]) < thresh) { atomicMin(&r.below, i); break; }
        }
        if (p.top_p < 1.0f) {
            const double thr = (double) p.top_p * r.total1;
            double cum = pre[(size_t) t * kWideChunks + c];
            for (int i = lo; i < hi; ++i) {
                cum += er[i];
                if (cum >= thr) { atomicMin(&r.cut, i); break; }
            }
        }
        return;
    }
    const double thr = (double) philox_uniform(p.seed, row_counter(p, t)) * r.total2;
    double cum = pre[(size_t) t * kWideChunks + c];
    for (int i = lo; i < hi; ++i) {
        cum += er[i];
        if (thr < cum) { atomicMin(&r.pick, i); break; }
    }
    if (query != nullptr && t < nq) {
        const int q = query[t];
        const int* irow = ids + (size_t) t * n_vocab;
        for (int i = lo; i < hi; ++i)
            if (irow[i] == q) { r.qpos = i; break; }
    }
    if (t < p.n_drawn && p.drafts != nullptr && p.q_ids != nullptr && p.q_n > 0) {
        const int d = p.drafts[t];
        const int* qi = p.q_ids + (size_t) t * p.q_n;
        const int qn = p.q_n < kWideMaxQ ? p.q_n : kWideMaxQ;
        const int* irow = ids + (size_t) t * n_vocab;
        for (int i = lo; i < hi; ++i) {
            const int v = irow[i];
            if (v == d) r.dpos = i;
            for (int j = 0; j < qn; ++j)
                if (qi[j] == v) { r.qpos_arr[j] = i; break; }
        }
    }
}

/// The picks and the query probabilities: one thread per row.
__global__ void sampler_wide_out_kernel(const unsigned* __restrict__ keys, const int* __restrict__ ids, int n_vocab,
                                        int n_rows, const double* __restrict__ e, const double* __restrict__ pre,
                                        const WideRow* __restrict__ st, const SamplerParams p,
                                        int t0, int* __restrict__ out, int nq, float* __restrict__ qprob) {
    const int t = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= n_rows) return;
    const unsigned* kr = keys + (size_t) t * n_vocab;
    const float ninf = __int_as_float(0xff800000);
    const WideRow& r = st[t];
    const bool live = wide_value(kr[0]) > ninf;   // else no selectable logit: the sentinel, id 0
    const int pi = r.pick < r.n_keep ? r.pick : (r.n_keep > 0 ? r.n_keep - 1 : 0);
    int pick_id = live && wide_value(kr[pi]) > ninf ? ids[(size_t) t * n_vocab + pi] : 0;
    if (live && t < p.n_drawn && r.n_keep > 0 && r.total2 > 0.0 &&
        p.drafts != nullptr && p.q_ids != nullptr && p.q_p != nullptr) {
        const int d = p.drafts[t];
        const int qn = p.q_n < kWideMaxQ ? p.q_n : kWideMaxQ;
        const int* qi = p.q_ids + (size_t) t * p.q_n;
        const float* qp = p.q_p + (size_t) t * p.q_n;
        const double* er = e + (size_t) t * n_vocab;
        const int* irow = ids + (size_t) t * n_vocab;
        double qd = 0.0;
        for (int j = 0; j < qn; ++j)
            if (qi[j] == d) { qd = (double) qp[j]; break; }
        const double pd = (r.dpos < r.n_keep) ? (er[r.dpos] / r.total2) : 0.0;
        const float keep = philox_uniform(p.seed, row_counter(p, t), kPhiloxKeep);
        if (qd > 0.0 && r.dpos < r.n_keep && (pd >= qd || (double) keep * qd < pd)) {
            pick_id = irow[r.dpos];
        } else {
            double overlap = 0.0;
            for (int j = 0; j < qn; ++j) {
                const int pos = r.qpos_arr[j];
                if (pos >= 0 && pos < r.n_keep) overlap += fmin(er[pos] / r.total2, (double) qp[j]);
            }
            const double mass = 1.0 - overlap;
            if (mass > 0.0) {
                const double thr = (double) philox_uniform(p.seed, row_counter(p, t)) * mass;
                const int C = (r.n_keep + kWideChunks - 1) / kWideChunks;
                auto cum_before_chunk = [&](int c) {
                    const int clo = min(r.n_keep, c * C);
                    double ov = 0.0;
                    for (int j = 0; j < qn; ++j) {
                        const int pos = r.qpos_arr[j];
                        if (pos >= 0 && pos < clo) ov += fmin(er[pos] / r.total2, (double) qp[j]);
                    }
                    return pre[(size_t) t * kWideChunks + c] / r.total2 - ov;
                };
                int lo_c = 0, hi_c = kWideChunks - 1;
                while (lo_c < hi_c) {
                    const int mid = (lo_c + hi_c + 1) >> 1;
                    if (mid * C < r.n_keep && cum_before_chunk(mid) <= thr) lo_c = mid;
                    else hi_c = mid - 1;
                }
                double cum = cum_before_chunk(lo_c);
                const int ilo = min(r.n_keep, lo_c * C), ihi = min(r.n_keep, ilo + C);
                int last_i = -1;
                for (int i = ilo; i < ihi; ++i) {
                    const double pi_v = er[i] / r.total2;
                    double qi_v = 0.0;
                    for (int j = 0; j < qn; ++j)
                        if (r.qpos_arr[j] == i) { qi_v = (double) qp[j]; break; }
                    const double rv = fmax(pi_v - qi_v, 0.0);
                    if (rv <= 0.0) continue;
                    cum += rv;
                    last_i = i;
                    if (thr < cum) { pick_id = irow[i]; last_i = -2; break; }
                }
                if (last_i >= 0) pick_id = irow[last_i];
            }
        }
    }
    out[t0 + t] = pick_id;
    if (qprob != nullptr && t0 + t < nq)
        qprob[t0 + t] = live && r.qpos < r.n_keep ? (float) (e[(size_t) t * n_vocab + r.qpos] / r.total2) : 0.0f;
}

// The wide path's buffers, one set per device, for kWideRows rows of the vocabulary:
// the keys and ids in, which the passes then reuse as their terms (8 bytes an entry), the sorted keys and ids, the
// chunk sums and prefixes, the rows' scan state and the sorts' own storage, one per row: the rows' sorts run on streams
// of their own (`side`, forked at `fork` and joined at `join`), since one row's sort leaves most of the card idle.
// Every stream of the device shares the set (a batch's sessions each have a stream; a set is ~50 MB at a 200K
// vocabulary): a pass records `done` on its stream, and a pass on another stream waits for it first.
// Grown (a grown-out set is retired, as the split's), never shrunk; false when the memory cannot be had.
struct WideBuffers {
    unsigned* keys_in;
    int* ids_in;
    double* terms;
    unsigned* keys;
    int* ids;
    double* part;
    double* pre;
    WideRow* rows;
    char* temp;             // kWideRows sorts' storage, `temp_stride` bytes apart
    size_t temp_bytes, temp_stride;
    cudaStream_t side[kWideRows - 1];   // rows 1.. sort there, row 0 on the caller's stream
    cudaEvent_t fork;
    cudaEvent_t join[kWideRows - 1];
    cudaEvent_t done;       // recorded on the caller's stream after the pass
};

// A set's bytes for `n_vocab` entries; `temp`: one sort's storage (256-byte rounded). 0 when the sort cannot size itself.
size_t wide_set_bytes(int n_vocab, size_t& temp) {
    temp = 0;
    if (cub::DeviceRadixSort::SortPairs(nullptr, temp, (const unsigned*) nullptr, (unsigned*) nullptr, (const int*) nullptr,
                                        (int*) nullptr, n_vocab, 0, 32) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    temp = (temp + 255) / 256 * 256;
    const size_t chunks = (size_t) kWideRows * kWideChunks * sizeof(double);
    const size_t state = ((size_t) kWideRows * sizeof(WideRow) + 255) / 256 * 256;
    const size_t row = (size_t) kWideRows * n_vocab * 4;
    return 4 * row + 2 * chunks + state + temp * kWideRows;
}

bool wide_buffers(void* stream, int n_vocab, WideBuffers& out) {
    struct Slot {
        int device;
        int n_vocab;
        void* base;
        size_t temp_bytes;
        cudaStream_t side[kWideRows - 1];
        cudaEvent_t fork;
        cudaEvent_t join[kWideRows - 1];
        cudaEvent_t done;
        void* last;          // the stream of the last pass (nullptr: none yet)
    };
    static std::mutex mu;
    static std::vector<Slot> slots;
    static std::vector<void*> retired;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    std::lock_guard<std::mutex> lock(mu);
    Slot* slot = nullptr;
    for (Slot& s : slots)
        if (s.device == device) slot = &s;
    if (slot == nullptr) {
        if (stream_capturing(stream)) return false;
        Slot ns{device, 0, nullptr, 0, {}, nullptr, {}, nullptr, nullptr};
        bool ok = cudaEventCreateWithFlags(&ns.fork, cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventCreateWithFlags(&ns.done, cudaEventDisableTiming) == cudaSuccess;
        for (int i = 0; ok && i < kWideRows - 1; ++i)
            ok = cudaStreamCreateWithFlags(&ns.side[i], cudaStreamNonBlocking) == cudaSuccess &&
                 cudaEventCreateWithFlags(&ns.join[i], cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            return false;
        }
        slots.push_back(ns);
        slot = &slots.back();
    }
    const size_t chunks = (size_t) kWideRows * kWideChunks * sizeof(double);
    const size_t state = ((size_t) kWideRows * sizeof(WideRow) + 255) / 256 * 256;
    if (slot->n_vocab < n_vocab) {
        size_t temp = 0;
        const size_t bytes = wide_set_bytes(n_vocab, temp);
        void* base = nullptr;
        if (bytes == 0 || stream_capturing(stream) || cudaMalloc(&base, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (slot->base != nullptr) retired.push_back(slot->base);
        slot->base = base;
        slot->n_vocab = n_vocab;
        slot->temp_bytes = temp;
    }
    char* b = (char*) slot->base;
    const size_t have = (size_t) kWideRows * slot->n_vocab * 4;
    out.keys_in = (unsigned*) b;
    out.ids_in = (int*) (b + have);
    out.terms = (double*) b;                 // row t's terms at t * n_vocab doubles: within keys_in and ids_in
    out.keys = (unsigned*) (b + 2 * have);
    out.ids = (int*) (b + 3 * have);
    out.part = (double*) (b + 4 * have);
    out.pre = (double*) (b + 4 * have + chunks);
    out.rows = (WideRow*) (b + 4 * have + 2 * chunks);
    out.temp = b + 4 * have + 2 * chunks + state;
    out.temp_bytes = slot->temp_bytes;
    out.temp_stride = slot->temp_bytes;
    for (int i = 0; i < kWideRows - 1; ++i) {
        out.side[i] = slot->side[i];
        out.join[i] = slot->join[i];
    }
    out.fork = slot->fork;
    out.done = slot->done;
    // after the last pass, which ran on another stream (in a capture: as an external event's wait node)
    const bool capturing = stream_capturing(stream);
    if (slot->last != nullptr && slot->last != stream &&
        cudaStreamWaitEvent((cudaStream_t) stream, slot->done, capturing ? cudaEventWaitExternal : 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    slot->last = stream;
    return true;
}

void sample_wide(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                 const SamplerParams& p, int k, int* out, const int* query, int n_query, float* qprob, void* stream) {
    WideBuffers w{};
    if (!wide_buffers(stream, n_vocab, w)) {
        basalt::log::error("basalt", "sample_tokens: no memory for a %d-entry list (top_k %d)", k, p.top_k);
        std::exit(1);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    const int nb = (n_vocab + kWideBlockSpan - 1) / kWideBlockSpan;
    const bool hist = history != nullptr && history_len > 0 && p.penalty_last_n > 0;
    for (int t0 = 0; t0 < n_tokens; t0 += kWideRows) {
        const int R = n_tokens - t0 < kWideRows ? n_tokens - t0 : kWideRows;
        SamplerParams pr = p;
        if (p.row_offsets) pr.row_offsets = p.row_offsets + t0;
        else pr.counter = p.counter + (uint64_t) t0;   // row t0 + t draws Philox(seed, counter + t0 + t)
        pr.n_drawn = p.n_drawn > t0 ? (p.n_drawn - t0) : 0;
        if (pr.n_drawn > 0) {
            pr.drafts = p.drafts + t0;
            pr.q_ids = p.q_ids + (size_t) t0 * p.q_n;
            pr.q_p = p.q_p + (size_t) t0 * p.q_n;
        }
        sampler_wide_keys_kernel<<<dim3((unsigned) nb, (unsigned) R), kWideKeyThreads, 0, cs>>>(
            logits + (size_t) t0 * n_vocab, n_vocab, hist ? history + (size_t) t0 * history_len : nullptr, history_len,
            pr, k, w.keys_in, w.ids_in, w.rows);
        // each row's sort on a stream of its own, joined before the terms
        if (R > 1 && cudaEventRecord(w.fork, cs) != cudaSuccess) {
            basalt::log::error("basalt", "sample_tokens sort: cannot fork the rows' sorts");
            std::exit(1);
        }
        for (int t = 0; t < R; ++t) {
            size_t temp = w.temp_bytes;
            const size_t o = (size_t) t * n_vocab;
            const cudaStream_t ss = t == 0 ? cs : w.side[t - 1];
            cudaError_t se = t == 0 ? cudaSuccess : cudaStreamWaitEvent(ss, w.fork, 0);
            if (se == cudaSuccess)
                se = cub::DeviceRadixSort::SortPairs(w.temp + (size_t) t * w.temp_stride, temp, w.keys_in + o, w.keys + o,
                                                     w.ids_in + o, w.ids + o, n_vocab, 0, 32, ss);
            if (se == cudaSuccess && t > 0) se = cudaEventRecord(w.join[t - 1], ss);
            if (se != cudaSuccess) {
                basalt::log::error("basalt", "sample_tokens sort: %s", cudaGetErrorString(se));
                std::exit(1);
            }
        }
        for (int t = 1; t < R; ++t)
            if (cudaStreamWaitEvent(cs, w.join[t - 1], 0) != cudaSuccess) {
                basalt::log::error("basalt", "sample_tokens sort: cannot join the rows' sorts");
                std::exit(1);
            }
        const dim3 grid(kWideChunks / 32, (unsigned) R), tgrid(kWideChunks / kWideTermChunks, (unsigned) R);
        if (p.top_p < 1.0f) {
            sampler_wide_terms_kernel<<<tgrid, kWideTermThreads, 0, cs>>>(w.keys, n_vocab, k, pr, 1, w.terms, w.part, w.rows);
            sampler_wide_scan_kernel<<<(unsigned) R, kWideChunks, 0, cs>>>(w.part, w.pre, 1, w.rows);
        }
        if (p.top_p < 1.0f || p.min_p > 0.0f)
            sampler_wide_search_kernel<<<grid, 32, 0, cs>>>(w.keys, w.ids, n_vocab, k, pr, 1, w.terms, w.pre, nullptr, 0,
                                                            w.rows);
        sampler_wide_terms_kernel<<<tgrid, kWideTermThreads, 0, cs>>>(w.keys, n_vocab, k, pr, 2, w.terms, w.part, w.rows);
        sampler_wide_scan_kernel<<<(unsigned) R, kWideChunks, 0, cs>>>(w.part, w.pre, 2, w.rows);
        // the query rows of this pass (row t0 + t asks for query[t0 + t])
        const int nq = n_query - t0 > 0 ? n_query - t0 : 0;
        sampler_wide_search_kernel<<<grid, 32, 0, cs>>>(w.keys, w.ids, n_vocab, k, pr, 2, w.terms, w.pre,
                                                        query != nullptr && nq > 0 ? query + t0 : nullptr, nq, w.rows);
        sampler_wide_out_kernel<<<1, 32, 0, cs>>>(w.keys, w.ids, n_vocab, R, w.terms, w.pre, w.rows, pr, t0, out,
                                                  qprob != nullptr ? n_query : 0, qprob);
    }
    if (cudaEventRecordWithFlags(w.done, cs, stream_capturing(stream) ? cudaEventRecordExternal : 0) != cudaSuccess) {
        basalt::log::error("basalt", "sample_tokens: cannot mark the wide pass done");
        std::exit(1);
    }
}

}  // namespace

size_t sampler_wide_bytes(int n_vocab) {
    size_t temp = 0;
    return n_vocab > 0 ? wide_set_bytes(n_vocab, temp) : 0;
}

bool sampler_wide_reserve(int n_vocab, void* stream) {
    WideBuffers w{};
    return n_vocab > 0 && wide_buffers(stream, n_vocab, w);
}

bool sample_greedy_cluster(const float* logits, int n_tokens, int n_vocab, int* out, void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return true;
    if (n_tokens > 65535) return false;
    // Per device (a layer split runs on several): 1 the cluster kernel runs here, 2 it does not - thread-block clusters, code built
    // for it (an older build's PTX holds a trap: the PTX version says which), and room for one cluster of kAmCtas CTAs.
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = kAmCtas;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(kAmCtas, 1, 1);
    cfg.blockDim = dim3(kAmThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = (cudaStream_t) stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (ok[dev] == 0) {
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        const bool runs = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          major >= 9 &&
                          cudaFuncGetAttributes(&fa, sampler_greedy_cluster_kernel) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, sampler_greedy_cluster_kernel, &cfg) ==
                              cudaSuccess &&
                          clusters >= 1;
        cudaGetLastError();
        ok[dev] = runs ? 1 : 2;
    }
    if (ok[dev] != 1) return false;
    cfg.gridDim = dim3(kAmCtas, (unsigned) n_tokens, 1);
    const cudaError_t e = cudaLaunchKernelEx(&cfg, sampler_greedy_cluster_kernel, logits, n_vocab, out);
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "sample_tokens cluster launch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool sample_greedy_top_prob(const float* logits, int n_tokens, int n_vocab, const int32_t* map, int* out, float* probs,
                            void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return true;
    if (n_tokens > 65535) return false;
    // per device, as in sample_greedy_cluster: 1 runs here, 2 does not
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = kAmCtas;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(kAmCtas, 1, 1);
    cfg.blockDim = dim3(kAmThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = (cudaStream_t) stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (ok[dev] == 0) {
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        const bool runs = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          major >= 9 &&
                          cudaFuncGetAttributes(&fa, sampler_greedy_top_prob_cluster_kernel) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, sampler_greedy_top_prob_cluster_kernel, &cfg) ==
                              cudaSuccess &&
                          clusters >= 1;
        cudaGetLastError();
        ok[dev] = runs ? 1 : 2;
    }
    if (ok[dev] != 1) return false;
    cfg.gridDim = dim3(kAmCtas, (unsigned) n_tokens, 1);
    const cudaError_t e = cudaLaunchKernelEx(&cfg, sampler_greedy_top_prob_cluster_kernel, logits, n_vocab, map, out,
                                             probs);
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "sample_greedy_top_prob launch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p, int* out, void* stream) {
    sample_tokens_probe(logits, n_tokens, n_vocab, history, history_len, p, out, nullptr, 0, nullptr, stream);
}

namespace {

// The sampled path's split: 0 the two launches (block lists, then one warp per row), 1 the one launch with k argmax
// rounds per warp (`sampler_fused_kernel`), 2 the one launch with bitonic networks (`sampler_sort_kernel`, top_k <= 32;
// a wider top_k takes 1), 3 the wide path at any length.  Every one picks the same token.  A list longer than 64
// takes the wide path whatever the split.
constexpr int kEngineSplit = 2;

void ensure_dynamic_smem(const void* func, int slot, unsigned shmem) {
    if (shmem <= 32u * 1024u) return;
    static std::mutex mu;
    static unsigned raised[2][64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    std::lock_guard<std::mutex> lock(mu);
    if (shmem <= raised[slot][dev]) return;
    if (cudaFuncSetAttribute(func, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shmem) == cudaSuccess)
        raised[slot][dev] = shmem;
    else
        (void) cudaGetLastError();
}

void sample_tokens_impl(int split, const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                        const SamplerParams& p, int* out, const int* query, int n_query, float* qprob, void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return;
    if (qprob == nullptr) n_query = 0;
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0)) {
        basalt::log::error("basalt", "sample_tokens: penalty_last_n %d needs a history (got %p, len %d)",
                     p.penalty_last_n, (const void*) history, history_len);
        std::exit(1);
    }
    const unsigned shmem = (history != nullptr && history_len > 0 && p.penalty_last_n > 0)
                               ? (unsigned) ((n_vocab + 31) / 32) * sizeof(unsigned)   // the penalty bitmap
                               : 0;
    const cudaStream_t cs = (cudaStream_t) stream;
    if (p.greedy || p.temperature <= 0.0f) {
        // Without penalties (shmem == 0: no window) with cluster support, a cluster of CTAs per token - the same token; see
        // `sampler_greedy_cluster_kernel`.
        // One block per token, 1,024 threads over the vocabulary.  See `sampler_greedy_kernel`.
        const int gthreads = 1024;
        if (!(shmem == 0 && p.logit_bias == nullptr && p.allow_mask == nullptr && sample_greedy_cluster(logits, n_tokens, n_vocab, out, stream))) {
            ensure_dynamic_smem((const void*) sampler_greedy_kernel, 0, shmem);
            sampler_greedy_kernel<<<(unsigned) n_tokens, gthreads, shmem, cs>>>(
                logits, n_vocab, history, history_len, p, p.penalty_last_n, p.penalty_last_n, out);
        }
    } else {
        // The split top_k over 4,096-logit blocks (61 per row for 248,320 logits).  The one-block kernel when the
        // split cannot run: a wider vocabulary than the merge holds, more than `kSplitMaxRows` rows (the engine
        // samples at most a verify window), a stream under capture, no scratch.
        const int k = sampled_k(p.top_k, n_vocab);
        const int n_blocks = (n_vocab + kSplitBlockSpan - 1) / kSplitBlockSpan;
        int2* scratch = nullptr;
        unsigned* done = nullptr;
        if (k <= kSelMax && split != 3 && n_blocks <= kSplitMaxBlocks && n_tokens <= kSplitMaxRows &&
            !stream_capturing(stream))
            // sized for 16 rows and 64 entries at least, so a verify window or a wider top_k does not regrow it
            scratch = split_scratch(stream, (size_t) (n_tokens > 16 ? n_tokens : 16) * n_blocks * kSelMax, &done);
        const dim3 grid((unsigned) n_blocks, (unsigned) n_tokens);
        if (k > kSelMax || split == 3) {
            sample_wide(logits, n_tokens, n_vocab, history, history_len, p, k, out, query, n_query, qprob, stream);
        } else if (scratch == nullptr) {
            ensure_dynamic_smem((const void*) sampler_one_block_kernel, 1, shmem);
            sampler_one_block_kernel<<<(unsigned) n_tokens, 1024, shmem, cs>>>(
                logits, n_vocab, history, history_len, p, out, query, n_query, qprob);
        } else if (split == 2 && k <= kSortSpan) {
            sampler_sort_kernel<<<grid, kSortWarps * 32, 0, cs>>>(logits, n_vocab, history, history_len, p, k, n_blocks,
                                                                  scratch, done, out, query, n_query, qprob);
        } else if (split >= 1) {
            sampler_fused_kernel<8, 16><<<grid, 512, 0, cs>>>(logits, n_vocab, history, history_len, p, k, n_blocks,
                                                              scratch, done, out, query, n_query, qprob);
        } else {
            sampler_split_part_kernel<<<grid, kSplitWarps * 32, 0, cs>>>(logits, n_vocab, history, history_len, p, k,
                                                                          n_blocks, scratch);
            sampler_split_merge_kernel<<<(unsigned) n_tokens, 32, 0, cs>>>(scratch, n_blocks, n_vocab, p, k, out,
                                                                          query, n_query, qprob);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "sample_tokens launch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream == nullptr) cudaDeviceSynchronize();
}

}  // namespace

bool sample_rows_supported(const SamplerParams* host, int n_rows, int n_vocab, void* stream) {
    if (n_rows <= 0 || n_rows > kSplitMaxRows || stream_capturing(stream)) return false;
    if ((n_vocab + kSplitBlockSpan - 1) / kSplitBlockSpan > kSplitMaxBlocks) return false;
    for (int t = 0; t < n_rows; ++t) {
        const SamplerParams& p = host[t];
        if (p.greedy || p.temperature <= 0.0f) continue;
        if (sampled_k(p.top_k, n_vocab) > kSortSpan || p.n_drawn > 1) return false;
    }
    return true;
}

namespace {
// the params' device copy, one per (device, stream) like the split's scratch; never freed
SamplerParams* rows_params_device(void* stream) {
    struct Slot { int device; void* stream; SamplerParams* ptr; };
    static std::mutex mu;
    static std::vector<Slot> slots;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return nullptr;
    std::lock_guard<std::mutex> lock(mu);
    for (const Slot& sl : slots)
        if (sl.device == device && sl.stream == stream) return sl.ptr;
    SamplerParams* d = nullptr;
    if (cudaMalloc((void**) &d, kSplitMaxRows * sizeof(SamplerParams)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    slots.push_back({device, stream, d});
    return d;
}
}  // namespace

void sample_rows_sorted(const float* logits, int n_rows, int n_vocab, const int* history, int history_len,
                        const SamplerParams* host_params, int* out, void* stream) {
    const cudaStream_t cs = (cudaStream_t) stream;
    SamplerParams* d_params = rows_params_device(stream);
    if (d_params == nullptr ||
        cudaMemcpyAsync(d_params, host_params, (size_t) n_rows * sizeof(SamplerParams), cudaMemcpyHostToDevice, cs) !=
            cudaSuccess) {
        basalt::log::error("basalt", "sample_rows_sorted: the params upload failed");
        std::exit(1);
    }
    const int n_blocks = (n_vocab + kSplitBlockSpan - 1) / kSplitBlockSpan;
    unsigned* done = nullptr;
    int2* scratch = split_scratch(stream, (size_t) (n_rows > 16 ? n_rows : 16) * n_blocks * kSelMax, &done);
    if (scratch == nullptr) {
        basalt::log::error("basalt", "sample_rows_sorted: no scratch");
        std::exit(1);
    }
    SamplerParams unused;
    sampler_sort_kernel<<<dim3((unsigned) n_blocks, (unsigned) n_rows), kSortWarps * 32, 0, cs>>>(
        logits, n_vocab, history, history_len, unused, 0, n_blocks, scratch, done, out, nullptr, 0, nullptr, d_params);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "sample_rows_sorted launch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void sample_tokens_probe(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                         const SamplerParams& p, int* out, const int* query, int n_query, float* qprob, void* stream) {
    sample_tokens_impl(kEngineSplit, logits, n_tokens, n_vocab, history, history_len, p, out, query, n_query, qprob,
                       stream);
}

void sample_tokens_split(int split, const float* logits, int n_tokens, int n_vocab, const int* history,
                         int history_len, const SamplerParams& p, int* out, const int* query, int n_query, float* qprob,
                         void* stream) {
    sample_tokens_impl(split, logits, n_tokens, n_vocab, history, history_len, p, out, query, n_query, qprob, stream);
}

}  // namespace basalt::kernels
