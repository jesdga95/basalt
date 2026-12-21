// src/kernels/cuda/expert_plan.cu - moe_plan and moe_sort (basalt/kernels/expert_plan.hpp).
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_plan.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// One block of NT threads (256, or 512 for more experts), a thread an expert: the (row, slot) pairs counted by expert (the
// experts on the card); every
// warp scans its experts' counts at once and adds the warps' before it, giving each used expert its group and first entry;
// each pair then takes its place in its group after the pairs before it that chose the same expert (plan_entries). The
// blob table (constant) is staged in shared memory before pdl_wait, the pairs' choices after it.
template <int kPlanThreads>
__global__ void __launch_bounds__(kPlanThreads) moe_plan_kernel(const int32_t* __restrict__ ids, int n, int n_expert,
                                                                 const unsigned long long* __restrict__ blobs, unsigned long long* __restrict__ ptr,
                                                                 int32_t* __restrict__ start, int32_t* __restrict__ n_groups,
                                                                 int32_t* __restrict__ dst, int32_t* __restrict__ tok, int k,
                                                                 uint32_t* __restrict__ tally, unsigned long long* __restrict__ rec_blobs,
                                                                 int32_t* __restrict__ rec_n) {
    extern __shared__ unsigned long long smb[];
    unsigned long long* blob = smb;                                // [n_expert]
    unsigned long long* gblob = smb + n_expert;                    // [n_expert]: group g's blob
    int32_t* count = reinterpret_cast<int32_t*>(smb + 2 * n_expert);   // [n_expert]
    int32_t* first = count + n_expert;                             // [n_expert]: the expert's first entry
    int32_t* wcnt = first + n_expert;                              // [kPlanThreads / 32][n_expert]: plan_entries' counts
    int32_t* sid = wcnt + kPlanThreads / 32 * n_expert;            // [n]: the pairs' experts
    __shared__ uint32_t wsum[kPlanThreads / 32];                     // each warp's entries and groups
    __shared__ int groups;
    const int e = threadIdx.x, w = e >> 5, lane = e & 31;
    if (e < n_expert) {
        blob[e] = blobs[e];
        count[e] = 0;
    }
    const int warps = min(kPlanThreads / 32, (n + 31) / 32);
    for (int j = e; j < warps * n_expert; j += kPlanThreads) wcnt[j] = 0;
    pdl_wait();
    pdl_launch_dependents();
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int x = ids[i];
        sid[i] = x;
        if (blob[x]) atomicAdd(&count[x], 1);
    }
    __syncthreads();
    const int c = e < n_expert ? count[e] : 0;
    // Entries and groups both fit in a half word, even for a whole plan.
    static_assert(kPlanMaxPairs < (1 << 16));
    uint32_t sum = ((uint32_t) c << 16) + (c > 0);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t t = __shfl_up_sync(0xffffffffu, sum, o);
        if (lane >= o) sum += t;
    }
    if (lane == 31) wsum[w] = sum;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kPlanThreads / 32 - 1; ++j)
        if (j < w) sum += wsum[j];
    const int entries = sum >> 16, used = sum & 0xffff;
    if (e < n_expert) first[e] = entries - c;
    if (c > 0) {
        gblob[used - 1] = blob[e];
        ptr[used - 1] = blob[e];
        start[used - 1] = entries - c;
    }
    if (e == kPlanThreads - 1) {   // the totals
        start[used] = entries;
        start[used + 1] = entries;
        *n_groups = used;
        groups = used;
    }
    __syncthreads();
    if (rec_blobs && e < kPlanAhead) {   // the window's first groups, for the next window's read-ahead
        const int ng = groups;
        rec_blobs[e] = e < ng ? gblob[e] : 0ull;
        if (e == 0) *rec_n = ng < kPlanAhead ? ng : kPlanAhead;
    }
    if (tally && c)   // a reduction (its result unused), so no thread waits on the load a plain add would make
        atomicAdd(&tally[e], (uint32_t) c);
    plan_entries<kPlanThreads>(sid, n, k, n_expert, blob, first, wcnt, dst, tok);
}

// ---- moe_sort: a stable counting sort of a prompt chunk's (row, slot) pairs by expert
constexpr int kSortPairs = 1024;   // pairs a counting block takes
constexpr int kMaxExpert = 512;
int sort_blocks(int pairs) { return (pairs + kSortPairs - 1) / kSortPairs; }

// Block b counts the experts of pairs [b kSortPairs, (b + 1) kSortPairs).
__global__ void __launch_bounds__(256) sort_count_kernel(const int32_t* __restrict__ ids, int pairs, int n_expert,
                                                         int32_t* __restrict__ counts) {
    __shared__ int32_t hist[kMaxExpert];
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) hist[e] = 0;
    __syncthreads();
    const int lo = blockIdx.x * kSortPairs, hi = min(pairs, lo + kSortPairs);
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x)
        if (ids[i] >= 0) atomicAdd(&hist[ids[i]], 1);   // a pair another card computes has no expert here
    __syncthreads();
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) counts[(size_t) blockIdx.x * n_expert + e] = hist[e];
}

// One block: each expert's first entry (bounds) and each counting block's first entry of each expert (counts, in place).
__global__ void __launch_bounds__(kMaxExpert) sort_scan_kernel(int32_t* __restrict__ counts, int n_blocks, int n_expert,
                                                               int pairs, int32_t* __restrict__ bounds) {
    constexpr int kWarps = kMaxExpert / 32;
    __shared__ int32_t wsum[kWarps];
    __shared__ int32_t all;
    const int e = threadIdx.x;
    const int lane = e & 31, warp = e >> 5;
    int run = 0;
    if (e < n_expert)
        for (int b = 0; b < n_blocks; ++b) {
            const int c = counts[(size_t) b * n_expert + e];
            counts[(size_t) b * n_expert + e] = run;
            run += c;
        }
    const int t = e < n_expert ? run : 0;
    int inc = t;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) wsum[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int ws = lane < kWarps ? wsum[lane] : 0;
#pragma unroll
        for (int o = 1; o < kWarps; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, ws, o);
            if (lane >= o) ws += v;
        }
        if (lane < kWarps) wsum[lane] = ws;
        if (lane == kWarps - 1) all = ws;
    }
    __syncthreads();
    const int exc = (warp > 0 ? wsum[warp - 1] : 0) + (inc - t);
    if (e < n_expert) {
        bounds[e] = exc;
        for (int b = 0; b < n_blocks; ++b) counts[(size_t) b * n_expert + e] += exc;
    }
    if (e == 0) bounds[n_expert] = all;
}

// 8 warps a counting block: each warp counts its contiguous slice of pairs in order (saving each pair's local rank in
// registers), then a coalesced cross-warp prefix scan computes each warp's exact starting offset per expert so all 8
// warps scatter in parallel with zero atomics and exact pair-order stability.
constexpr int kScatWarps = 8;
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
sort_scatter_kernel(const int32_t* __restrict__ ids, int pairs, int k, int n_expert,
                    const int32_t* __restrict__ counts, int32_t* __restrict__ tok, int32_t* __restrict__ dst,
                    int32_t* __restrict__ exp) {
    constexpr int kChunk = kSortPairs / kWarps;
    constexpr int kIters = kChunk / 32;
    static_assert(kChunk * kWarps == kSortPairs && kIters * 32 == kChunk, "scatter tiling");
    __shared__ int32_t s_wcnt[kWarps * kMaxExpert];
    const int tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    for (int e = lane; e < n_expert; e += 32) s_wcnt[w * kMaxExpert + e] = 0;
    __syncwarp();
    const int lo = blockIdx.x * kSortPairs, hi = min(pairs, lo + kSortPairs);
    const int wlo = lo + w * kChunk;
    int ev[kIters], lr[kIters];
#pragma unroll
    for (int j = 0; j < kIters; ++j) {
        const int i = wlo + j * 32 + lane;
        const int e = i < hi ? ids[i] : -1;
        const unsigned same = __match_any_sync(0xffffffffu, e);
        const int rank = __popc(same & ((1u << lane) - 1u));
        ev[j] = e;
        if (e >= 0) lr[j] = s_wcnt[w * kMaxExpert + e] + rank;
        __syncwarp();
        if (e >= 0 && rank == 0) s_wcnt[w * kMaxExpert + e] += __popc(same);
        __syncwarp();
    }
    __syncthreads();
    for (int e = tid; e < n_expert; e += kWarps * 32) {
        int acc = counts[(size_t) blockIdx.x * n_expert + e];
#pragma unroll
        for (int ww = 0; ww < kWarps; ++ww) {
            const int c = s_wcnt[ww * kMaxExpert + e];
            s_wcnt[ww * kMaxExpert + e] = acc;
            acc += c;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kIters; ++j) {
        const int e = ev[j];
        if (e >= 0) {
            const int i = wlo + j * 32 + lane;
            const int at = s_wcnt[w * kMaxExpert + e] + lr[j];
            tok[at] = i / k;
            dst[at] = i;
            if (exp) exp[at] = e;
        }
    }
}

}  // namespace

void moe_plan_warm(int n_expert) {
    if (n_expert <= 256 || n_expert > 512) return;
    // The shared-memory limit belongs to the card the kernel runs on: each card sets its own, once (setting it again
    // is harmless, so two threads racing on one card need no lock).
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = -1;
    }
    static std::atomic<uint64_t> set_on{0};
    const uint64_t bit = dev >= 0 && dev < 64 ? uint64_t(1) << dev : 0;
    if (bit != 0 && (set_on.load(std::memory_order_acquire) & bit)) return;
    const size_t max_smem = (size_t) 512 * (2 * sizeof(unsigned long long) + (2 + 512 / 32) * sizeof(int32_t)) +
                            (size_t) kPlanMaxPairs * sizeof(int32_t);
    if (cudaFuncSetAttribute(moe_plan_kernel<512>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) max_smem) !=
        cudaSuccess)
        throw std::runtime_error("moe_plan: the 512-expert plan's shared memory");
    if (bit != 0) set_on.fetch_or(bit, std::memory_order_release);
}

void moe_plan(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* blobs, unsigned long long* ptr,
              int32_t* start, int32_t* n_groups, int32_t* dst, int32_t* tok, void* stream, uint32_t* tally,
              unsigned long long* rec_blobs, int32_t* rec_n) {
    const int n = rows * k;
    if (n <= 0) return;
    if (n > kPlanMaxPairs) throw std::runtime_error("moe_plan: more pairs than kPlanMaxPairs");
    if (n_expert > 512) throw std::runtime_error("moe_plan: more than 512 experts");
    const auto smem = [&](int nt) {
        return (size_t) n_expert * (2 * sizeof(unsigned long long) + (2 + nt / 32) * sizeof(int32_t)) + (size_t) n * sizeof(int32_t);
    };
    if (n_expert <= 256)
        launch_pdl(moe_plan_kernel<256>, dim3(1), dim3(256), smem(256), (cudaStream_t) stream, ids, n, n_expert, blobs, ptr,
                   start, n_groups, dst, tok, k, tally, rec_blobs, rec_n);
    else {
        moe_plan_warm(n_expert);
        launch_pdl(moe_plan_kernel<512>, dim3(1), dim3(512), smem(512), (cudaStream_t) stream, ids, n, n_expert, blobs, ptr,
                   start, n_groups, dst, tok, k, tally, rec_blobs, rec_n);
    }
    check("moe_plan");
}

size_t moe_sort_scratch(int pairs, int n_expert) { return (size_t) sort_blocks(pairs) * (size_t) n_expert * sizeof(int32_t); }

void moe_sort(const int32_t* ids, int rows, int k, int n_expert, void* scratch, int32_t* bounds, int32_t* tok, int32_t* dst,
              int32_t* exp, void* stream) {
    const int pairs = rows * k;
    if (pairs <= 0) return;
    if (n_expert > kMaxExpert) throw std::runtime_error("moe_sort: more than 512 experts");
    cudaStream_t s = (cudaStream_t) stream;
    int32_t* counts = static_cast<int32_t*>(scratch);
    const int nb = sort_blocks(pairs);
    sort_count_kernel<<<nb, 256, 0, s>>>(ids, pairs, n_expert, counts);
    check("moe_sort/count");
    sort_scan_kernel<<<1, kMaxExpert, 0, s>>>(counts, nb, n_expert, pairs, bounds);
    check("moe_sort/scan");
    sort_scatter_kernel<kScatWarps><<<nb, kScatWarps * 32, 0, s>>>(ids, pairs, k, n_expert, counts, tok, dst, exp);
    check("moe_sort/scatter");
}

}  // namespace basalt::kernels
