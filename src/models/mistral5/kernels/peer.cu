// src/models/mistral5/kernels/peer.cu - the exchange between the main card and a second card (kernels.hpp, PeerLink and
// PeerChain). The second card runs these too, so the file is compiled for the older architectures a peer build covers.
#include "basalt/models/mistral5/kernels.hpp"

#include "peer_flags.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

constexpr int kRingThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

// The main card's send of a layer to one second card (`which` 0: the link's card, 1: link.second): ids and rows into its memory, then (the
// last block) the count (the first send only) and that card's flag. A layer with two cards sends to each in a launch of its own.
__global__ void __launch_bounds__(kRingThreads) peer_send_kernel(PeerLink l, int which, const int32_t* __restrict__ ids,
                                                                 const float4* __restrict__ x, int pairs, int n4) {
    const int stride = gridDim.x * kRingThreads, first = blockIdx.x * kRingThreads + threadIdx.x;
    int32_t* to_ids = which ? l.second.ids : l.ids;
    float4* to = reinterpret_cast<float4*>(which ? l.second.lat : l.lat);
    for (int i = first; i < pairs; i += stride) to_ids[i] = ids[i];
    for (int i = first; i < n4; i += stride) to[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(l.arrive, 1u) == gridDim.x - 1) {
        atomicExch(l.arrive, 0u);
        unsigned long long v = load_flag(l.sent);
        if (!which) {
            v += 1;
            store_flag(l.sent, v);
            __threadfence_system();
        }
        store_flag(which ? l.second.go : l.go, v);
    }
}

constexpr int kWarmBlocks = 64;   // the blocks that pull the next weights into L2 while block 0 waits

__global__ void __launch_bounds__(kRingThreads) peer_wait_kernel(PeerLink l, const char* warm, size_t warm_bytes) {
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0 && !*l.lost && wait_flag(l.done, load_flag(l.sent), l.lost, 3) && l.second.done)
            wait_flag(l.second.done, load_flag(l.sent), l.lost, 3);
        return;
    }
    const size_t lines = warm_bytes / 128, per = (lines + gridDim.x - 2) / (gridDim.x - 1);
    const size_t l0 = (size_t) (blockIdx.x - 1) * per, l1 = l0 + per < lines ? l0 + per : lines;
    for (size_t i = l0 + threadIdx.x; i < l1; i += kRingThreads) asm volatile("prefetch.global.L2 [%0];" ::"l"(warm + i * 128));
}

__global__ void peer_take_kernel(PeerChain c) {
    if (!c.live) return;
    unsigned long long v = 0;
    if (!wait_flag(c.go, load_flag(c.last) + 1, c.lost, 1, &v, c.layer)) return;
    store_flag(c.last, v);
}

// The rows of the pairs the peer card computed, to the main card: a warp an entry of the plan (the row of pair dst[i]), eight
// entries a block. The block's stores are fenced once, by one thread after the barrier (a fence is cumulative over the barrier,
// as the grid barrier of cooperative groups relies on): a fence in every warp took 16 to 19 percent longer on a card that is
// slow to wait for its stores, and one in every thread of a block that stores an entry 4.8 times as long. An entry outside the
// window's pairs is skipped. The last block to count in raises the main card's flag (unless a wait gave up), and a plan
// without an entry has block 0 raise it.
constexpr int kReturnWarps = kRingThreads / 32, kReturnVec = 6;   // entries a block; 16-byte loads a lane has out before its stores

__global__ void __launch_bounds__(kRingThreads) peer_return_kernel(PeerChain c, const float4* __restrict__ out, float4* __restrict__ rows,
                                                                   const int32_t* __restrict__ dst, const int32_t* __restrict__ start,
                                                                   const int32_t* __restrict__ n_groups, int n4, int pairs) {
    if (!c.live) return;
    const int total = start[*n_groups], blocks = (total + kReturnWarps - 1) / kReturnWarps;
    if (blockIdx.x >= blocks && blockIdx.x > 0) return;
    const int i = blockIdx.x * kReturnWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i < total && (unsigned) dst[i] < (unsigned) pairs) {
        const size_t at = (size_t) dst[i] * n4;
        for (int j0 = lane; j0 < n4; j0 += 32 * kReturnVec) {
            float4 v[kReturnVec];
#pragma unroll
            for (int q = 0; q < kReturnVec; ++q)
                if (j0 + 32 * q < n4) v[q] = out[at + j0 + 32 * q];
#pragma unroll
            for (int q = 0; q < kReturnVec; ++q)
                if (j0 + 32 * q < n4) rows[at + j0 + 32 * q] = v[q];
        }
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    if (blocks > 0) {
        // the barrier above puts every warp's stores before this thread's fence in causality order, and a fence is cumulative:
        // one fence covers the block, as in the grid barrier of cooperative groups
        __threadfence_system();
        if (atomicAdd(c.arrive, 1u) != (unsigned) blocks - 1) return;
        atomicExch(c.arrive, 0u);
    }
    const int32_t gone = *c.lost;   // the mapped word is read once, by this thread: every thread reading it is a read across the link each
    __threadfence_system();
    if (gone) return;
    store_flag(c.done, load_flag(c.last));
    __threadfence_system();
}

}  // namespace

void peer_send(const PeerLink& link, const int32_t* ids, const float* x, int rows, int k, int width, void* stream) {
    if (rows <= 0) return;
    if (rows > kPeerRows || rows * k > kPeerPairs || width % 4 != 0 || (uintptr_t) x % 16 != 0)
        throw std::runtime_error("mistral5 peer_send: rows, pairs or width");
    for (int which = 0; which < (link.second.go ? 2 : 1); ++which) {
        peer_send_kernel<<<rows > 8 ? 16 : 4, kRingThreads, 0, (cudaStream_t) stream>>>(link, which, ids, reinterpret_cast<const float4*>(x),
                                                                                       rows * k, rows * width / 4);
        check("peer_send");
    }
}

void peer_wait(const PeerLink& link, void* stream, const void* warm, size_t warm_bytes) {
    const bool warmers = warm != nullptr && warm_bytes >= 128;
    peer_wait_kernel<<<warmers ? 1 + kWarmBlocks : 1, warmers ? kRingThreads : 1, 0, (cudaStream_t) stream>>>(
        link, static_cast<const char*>(warm), warmers ? warm_bytes : 0);
    check("peer_wait");
}

void peer_take(const PeerChain& c, void* stream) {
    peer_take_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(c);
    check("peer_take");
}

void peer_return(const PeerChain& c, const float* out, float* rows, const int32_t* dst, const int32_t* start,
                 const int32_t* n_groups, int pairs, int width, void* stream) {
    if (pairs <= 0 || pairs > kPeerPairs || width % 4 != 0 || (uintptr_t) out % 16 != 0 || (uintptr_t) rows % 16 != 0 ||
        (c.live && c.arrive == nullptr))
        throw std::runtime_error("mistral5 peer_return: pairs, width, alignment or counter");
    peer_return_kernel<<<(pairs + kReturnWarps - 1) / kReturnWarps, kRingThreads, 0, (cudaStream_t) stream>>>(c, reinterpret_cast<const float4*>(out),
                                                                          reinterpret_cast<float4*>(rows), dst, start, n_groups, width / 4, pairs);
    check("peer_return");
}

}  // namespace basalt::models::mistral5
