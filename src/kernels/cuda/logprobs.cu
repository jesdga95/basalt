// src/kernels/cuda/logprobs.cu - a pick's log probability and its row's likeliest tokens (see the header).
#include "basalt/kernels/logprobs.hpp"

#include <cuda_runtime.h>

#include <cmath>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
// a chunk's scratch, `cap` entries wide: max, (pad), exp sum (double), top ids, top values
__host__ __device__ constexpr int part_floats(int cap) { return logprob_part_floats(cap); }
constexpr int kMaxVocab = 1 << 20;              // the widest head the merge's shared memory holds

// the better of two (value, id) entries: the larger value, ties to the lower id
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

// The block's best (value, id) of every thread's own `bv`/`bi`: within each warp, then across the warps through shared
// memory. Every thread gets the result.
__device__ void block_best(float& bv, int& bi, float* s_v, int* s_i, int tid) {
    // Match equal scores (including the two zeros) by id, but keep the chosen score's original bits.
    const auto best = [](float& v, int& id) {
        const int bits = __float_as_int(v);
        const int key = bits < 0 ? -(bits & 0x7fffffff) : bits;
        const int mx = __reduce_max_sync(0xffffffffu, key);
        const int win = __reduce_min_sync(0xffffffffu, key == mx ? id : 0x7fffffff);
        const unsigned mask = __ballot_sync(0xffffffffu, key == mx && id == win);
        v = __shfl_sync(0xffffffffu, v, __ffs(mask) - 1);
        id = win;
    };
    best(bv, bi);
    if ((tid & 31) == 0) { s_v[tid >> 5] = bv; s_i[tid >> 5] = bi; }
    __syncthreads();
    bv = s_v[tid % kWarps];
    bi = s_i[tid % kWarps];
    best(bv, bi);
    __syncthreads();
}

// chunk `chunk` of row `row`: its max, the sum of exp(x - max) and its `top` likeliest entries (raw logits), into `part`.
// `logits` starts at token `at0` of each row.
__device__ void chunk_stage(const float* __restrict__ logits, int64_t ld, int n_vocab, int top, float* __restrict__ part, int cap,
                            int at0, int chunk, int row, int tid) {
    // Keep the logits in registers. Each round clears one bit in the winning thread.
    static_assert(kLogprobChunk % kThreads == 0);
    constexpr int kItems = kLogprobChunk / kThreads;
    static_assert(kItems <= 32);
    float x[kItems];
    unsigned live = 0;
    __shared__ float s_v[kWarps];
    __shared__ int s_i[kWarps];
    __shared__ double s_d[kWarps];
    const int i0 = chunk * kLogprobChunk;
    const int n = min(kLogprobChunk, n_vocab - i0);
    const float* src = logits + (size_t) row * (size_t) ld + (i0 - at0);
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < kItems; ++k) {
        const int i = tid + k * kThreads;
        x[k] = i < n ? src[i] : -INFINITY;
        mx = fmaxf(mx, x[k]);
        if (i < n) live |= 1u << k;
    }
    float bv = mx;
    int bi = 0;
    block_best(bv, bi, s_v, s_i, tid);   // (the max; the ids are not read)
    mx = bv;
    double sum = 0.0;
    if (isfinite(mx)) {
#pragma unroll
        for (int k = 0; k < kItems; ++k) sum += (double) expf(x[k] - mx);
    } else if (mx > 0.0f) {
#pragma unroll
        for (int k = 0; k < kItems; ++k) sum += x[k] == mx ? 1.0 : 0.0;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((tid & 31) == 0) s_d[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        double total = 0.0;
        for (int w = 0; w < kWarps; ++w) total += s_d[w];
        part[0] = mx;
        reinterpret_cast<double*>(part)[1] = total;
    }
    for (int j = 0; j < top; ++j) {
        bv = -INFINITY;
        bi = 0x7fffffff;
#pragma unroll
        for (int k = 0; k < kItems; ++k) {
            const int id = i0 + tid + k * kThreads;
            if ((live & (1u << k)) && better(x[k], id, bv, bi)) { bv = x[k]; bi = id; }
        }
        block_best(bv, bi, s_v, s_i, tid);
        if (bi < n_vocab && (bi - i0) % kThreads == tid) live &= ~(1u << ((bi - i0) / kThreads));
        if (tid == 0) {
            reinterpret_cast<int*>(part)[4 + j] = bi;
            part[4 + cap + j] = bv;
        }
    }
}

// row `row`: the chunks merged in order, then the top entries among their candidates. Without `logits` the pick has no value.
__device__ void merge_stage(const float* __restrict__ logits, int64_t ld, int n_vocab, const int32_t* __restrict__ picks, int top,
                            float* __restrict__ out, const float* __restrict__ scratch, int cap, int row, int tid) {
    const int kPart = part_floats(cap);
    __shared__ float s_v[kWarps];
    __shared__ int s_i[kWarps];
    __shared__ double s_lse;
    __shared__ double s_inf_lp;
    __shared__ double s_c[(kMaxVocab + kLogprobChunk - 1) / kLogprobChunk];
    const int nc = row_logprobs_chunks(n_vocab);
    const float* parts = scratch + (size_t) row * nc * kPart;
    float* o = out + (size_t) row * kLogprobStride;
    float bv = -INFINITY;
    int bi = 0;
    for (int c = tid; c < nc; c += kThreads) bv = fmaxf(bv, parts[(size_t) c * kPart]);
    block_best(bv, bi, s_v, s_i, tid);   // (the max; the ids are not read)
    const float mx = bv;
    for (int c = tid; c < nc; c += kThreads) {   // each chunk's sum rescaled to the row's max, one thread a chunk
        const float cmx = parts[(size_t) c * kPart];
        const double csum = reinterpret_cast<const double*>(parts + (size_t) c * kPart)[1];
        if (isfinite(mx)) {
            s_c[c] = isfinite(cmx) ? csum * exp((double) cmx - (double) mx) : 0.0;
        } else if (mx > 0.0f) {
            s_c[c] = cmx == mx ? csum : 0.0;
        } else {
            s_c[c] = 0.0;
        }
    }
    __syncthreads();
    if (tid == 0) {
        double sum = 0.0;
        for (int c = 0; c < nc; ++c) sum += s_c[c];   // in chunk order
        const double lse = isfinite(mx) ? ((double) mx + log(sum)) : (mx > 0.0f ? (double) INFINITY : (double) -INFINITY);
        const double inf_lp = (mx > 0.0f && sum > 0.0) ? (sum > 1.0 ? -log(sum) : 0.0) : (double) -INFINITY;
        s_lse = lse;
        s_inf_lp = inf_lp;
        const int pick = logits ? picks[row] : -1;
        if (pick >= 0 && pick < n_vocab) {
            const float lp = logits[(size_t) row * (size_t) ld + pick];
            if (isfinite(mx)) o[0] = (float) ((double) lp - lse);
            else if (mx > 0.0f) o[0] = lp == mx ? (float) inf_lp : -INFINITY;
            else o[0] = -INFINITY;
        } else {
            o[0] = -INFINITY;
        }
        o[1] = (float) lse;
    }
    __syncthreads();
    const double lse = s_lse;
    const double inf_lp = s_inf_lp;
    // Each chunk already ranks its candidates. Compare just the heads of the lists and advance
    // the winner. A list can advance at most j times before round j, including a short padded list.
    constexpr int kLists = (kMaxVocab + kThreads * kLogprobChunk - 1) / (kThreads * kLogprobChunk);
    int next[kLists] = {};
    for (int j = 0; j < top; ++j) {
        bv = -INFINITY;
        bi = 0x7fffffff;
#pragma unroll
        for (int l = 0; l < kLists; ++l) {
            const int c = tid + l * kThreads;
            if (c < nc) {
                const float* part = parts + (size_t) c * kPart;
                const int id = reinterpret_cast<const int*>(part)[4 + next[l]];
                const float v = part[4 + cap + next[l]];
                if (id < n_vocab && better(v, id, bv, bi)) { bv = v; bi = id; }
            }
        }
        block_best(bv, bi, s_v, s_i, tid);
#pragma unroll
        for (int l = 0; l < kLists; ++l)
            if (bi / kLogprobChunk == tid + l * kThreads) ++next[l];
        if (tid == 0) {
            const bool real = bi < n_vocab;
            reinterpret_cast<int*>(o)[2 + 2 * j] = real ? bi : -1;
            if (!real) {
                o[3 + 2 * j] = -INFINITY;
            } else if (isfinite(mx)) {
                o[3 + 2 * j] = (float) ((double) bv - lse);
            } else if (mx > 0.0f) {
                o[3 + 2 * j] = bv == mx ? (float) inf_lp : -INFINITY;
            } else {
                o[3 + 2 * j] = -INFINITY;
            }
        }
    }
}

__global__ void __launch_bounds__(kThreads) chunk_kernel(const float* __restrict__ logits, int64_t ld, int n_vocab, int top,
                                                         float* __restrict__ parts, int cap, int first, int part_chunks) {
    const int c = (int) blockIdx.x, row = (int) blockIdx.y;
    chunk_stage(logits, ld, n_vocab, top, parts + ((size_t) row * part_chunks + c) * part_floats(cap), cap, first * kLogprobChunk,
                first + c, row, (int) threadIdx.x);
}

__global__ void __launch_bounds__(kThreads) merge_kernel(const float* __restrict__ logits, int64_t ld, int n_vocab,
                                                         const int32_t* __restrict__ picks, int top,
                                                         float* __restrict__ out, const float* __restrict__ scratch, int cap) {
    merge_stage(logits, ld, n_vocab, picks, top, out, scratch, cap, (int) blockIdx.x, (int) threadIdx.x);
}

}  // namespace

void row_logprobs(const float* logits, int n_rows, int n_vocab, const int32_t* picks, int top, float* out, float* scratch,
                  void* stream, int64_t ld) {
    if (ld == 0) ld = n_vocab;
    if (n_rows <= 0 || n_vocab <= 0 || n_vocab > kMaxVocab) return;
    top = top < 0 ? 0 : top > kLogprobMaxTop ? kLogprobMaxTop : top;
    const cudaStream_t st = (cudaStream_t) stream;
    const int nc = row_logprobs_chunks(n_vocab);
    chunk_kernel<<<dim3((unsigned) nc, (unsigned) n_rows), kThreads, 0, st>>>(logits, ld, n_vocab, top, scratch, kLogprobMaxTop, 0, nc);
    merge_kernel<<<n_rows, kThreads, 0, st>>>(logits, ld, n_vocab, picks, top, out, scratch, kLogprobMaxTop);
}

void row_logprob_parts(const float* logits, int n_rows, int n_vocab, int first_chunk, int chunks, int top, float* parts,
                       int part_chunks, void* stream, int64_t ld) {
    if (n_rows <= 0 || chunks <= 0 || n_vocab <= 0 || n_vocab > kMaxVocab) return;
    chunk_kernel<<<dim3((unsigned) chunks, (unsigned) n_rows), kThreads, 0, (cudaStream_t) stream>>>(logits, ld, n_vocab, top, parts,
                                                                                                    top, first_chunk, part_chunks);
}

void row_logprobs_from_parts(const float* parts, int n_rows, int n_vocab, int top, float* out, void* stream) {
    if (n_rows <= 0 || n_vocab <= 0 || n_vocab > kMaxVocab) return;
    merge_kernel<<<n_rows, kThreads, 0, (cudaStream_t) stream>>>(nullptr, 0, n_vocab, nullptr, top, out, parts, top);
}

}  // namespace basalt::kernels
