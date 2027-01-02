// src/models/gemma4/kernels/attn_split.cuh - how the decode attention splits a row's keys (attn.cu, attn_mma.cu): in
// chunks by the row's own key count, so a row's bits do not depend on the other rows of its call; each chunk's
// (max, sum, unnormalized output) per query head goes to the scratch [row][head][chunk][hd + 2], merged by attn.cu.
#pragma once

#include "basalt/models/gemma4/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::gemma4 {

constexpr int kMaxChunks = 96;     // chunks a row's keys split into at most
constexpr int kMinChunk = 16;      // keys a chunk holds at least

// A row's split: its first key and key count, its chunk length and count, from its own position only.
struct Split {
    int64_t lo, n;
    int64_t len;
    int chunks;
};
__host__ __device__ __forceinline__ int64_t chunk_len(int64_t n, int max_chunks = kMaxChunks) {
    const int64_t len = (n + max_chunks - 1) / max_chunks;
    return len < kMinChunk ? kMinChunk : (len + 31) / 32 * 32;
}
// The most chunks any row of at most n keys splits into (a launch's grid; chunk_len is not monotonic in n).
inline int64_t chunk_bound(int64_t n, int max_chunks = kMaxChunks) {
    const int64_t b = (n + kMinChunk - 1) / kMinChunk;
    return b < max_chunks ? b : max_chunks;
}
__device__ __forceinline__ Split split_of(int pos, int window, int max_chunks = kMaxChunks,
                                          int swa_skip_lo = 0, int swa_skip_hi = 0) {
    Split s;
    s.lo = window > 0 && pos - window + 1 > 0 ? pos - window + 1 : 0;
    if (window > 0 && swa_skip_lo == 0 && swa_skip_hi > 0 && s.lo < swa_skip_hi)
        s.lo = swa_skip_hi <= pos ? swa_skip_hi : pos;
    s.n = pos - s.lo + 1;
    s.len = chunk_len(s.n, max_chunks);
    s.chunks = (int) ((s.n + s.len - 1) / s.len);
    return s;
}

// SM-wave-aligned max chunk count for full-attention decode on the active CUDA device (modeled on
// basalt/kernels/slices.hpp): minimizes waves-per-chunk across 1 and 2 blocks/SM, larger count on tie.
inline int dec_max_chunks(int n_kv) {
    if (n_kv <= 0) return 64;
    static int sms_cache[16] = {};
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
        sms = sms_cache[dev];
        if (sms <= 0 && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0)
            sms_cache[dev] = sms;
    } else if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        sms = 0;
    }
    if (sms <= 0) return 64;
    int best = kMaxChunks;
    double best_cost = -1.0;
    for (int count = kMaxChunks; count >= 32; --count) {
        const long long blocks = (long long) n_kv * count;
        const long long w1 = (blocks + sms - 1) / sms;
        const long long w2 = (blocks + 2 * sms - 1) / (2 * sms);
        const double cost = (double) (w1 + w2) / (double) count;
        if (best_cost < 0.0 || cost < best_cost - 1e-12) {
            best = count;
            best_cost = cost;
        }
    }
    return best;
}

// The chunks of every row (`a.max_keys` bounds the grid) into a.scratch, on the tensor cores (attn_mma.cu).
void attn_chunks(const Attn& a, int rows, int max_chunks, cudaStream_t st);

}  // namespace basalt::models::gemma4
