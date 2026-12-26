#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/kernels/tp_sync.cuh"
#include "q8_1_put.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;
using bk::TpLink;
using bk::TpSync;
using namespace bk::tp_detail;

constexpr int kSlotsMax = 16;    // the routed slots a row at most (latent_combine's kMaxSlots)
constexpr int kRowThreads = 256; // a row's block
constexpr int kOneThreads = 512; // the single-block exchanges

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

bool aligned16(const void* p) { return ((uintptr_t) p & 15u) == 0; }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The block's sum of v (every thread gets it), in a fixed order: ops.cu's block_sum for kT threads.
template <int kT>
__device__ float block_sum(float v) {
    __shared__ float part[kT / 32];
    __shared__ float total;
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kT / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
// rank 0's value first on both ranks
__device__ __forceinline__ float4 pair_sum(int rank, float4 mine, float4 peer) {
    return rank == 0 ? add4(mine, peer) : add4(peer, mine);
}
__device__ __forceinline__ float sq4(float4 v) { return v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }

__device__ __forceinline__ float4 ld_cv_v4_f32(const float4* p) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

// The row's routed slots this rank sums: weight, whether the slot is taken, and whether it comes from CPU host_rows.
struct Slots {
    float w[kSlotsMax];
    bool on[kSlotsMax];
    bool host[kSlotsMax];
};

template <bool kMerge = false>
__device__ __forceinline__ bool load_slots(Slots& s, const float* w, const int32_t* ids, const uint8_t* own_mask,
                                           const unsigned long long* ring_tab, int64_t row, int k) {
    bool row_cpu = false;
#pragma unroll
    for (int j = 0; j < kSlotsMax; ++j) {
        bool ok = false, fh = false;
        if (j < k) {
            const int32_t id = ids[row * k + j];
            ok = id >= 0 && (own_mask == nullptr || own_mask[id] != 0);
            if constexpr (kMerge) {
                fh = ok && ring_tab != nullptr && ring_tab[id] == 0;
                row_cpu = row_cpu || fh;
            }
        }
        s.on[j] = ok;
        s.host[j] = fh;
        s.w[j] = ok ? w[row * k + j] : 0.f;
    }
    return row_cpu;
}

// Columns [4 v, 4 v + 4) of the row's masked weighted sum, in slot order.
template <bool kMerge = false>
__device__ __forceinline__ float4 masked_vec(const Slots& s, const float* e, const float* host_rows, bool host_ok,
                                             int64_t row, int k, int width, int v) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int j = 0; j < kSlotsMax; ++j) {
        if (j < k && s.on[j]) {
            float4 x;
            if constexpr (kMerge) {
                if (s.host[j]) {
                    if (!host_ok) continue;
                    x = ld_cv_v4_f32(reinterpret_cast<const float4*>(host_rows + (size_t) (row * k + j) * (size_t) width) + v);
                } else {
                    x = reinterpret_cast<const float4*>(e + (size_t) (row * k + j) * (size_t) width)[v];
                }
            } else {
                x = reinterpret_cast<const float4*>(e + (size_t) (row * k + j) * (size_t) width)[v];
            }
            acc.x += s.w[j] * x.x;
            acc.y += s.w[j] * x.y;
            acc.z += s.w[j] * x.z;
            acc.w += s.w[j] * x.w;
        }
    }
    return acc;
}

// Thread 0 of each block: our pushes are out, the peer's are in (the multi-block form: the last block to arrive publishes
// the epoch; over the host link the others wait for its local broadcast before they read the mapped inbox).
template <bool kMulti>
__device__ __forceinline__ uint32_t exchange_signal(uint64_t ep, uint64_t* my_epoch, uint64_t* peer_sig,
                                                    uint32_t* arrive_cnt) {
    if constexpr (!kMulti) {
        st_release_sys_u64(peer_sig, ep);
        return 1u;
    } else {
        const bool last = last_arrival(arrive_cnt, gridDim.x);
        if (last) {
            st_release_gpu_u64(my_epoch, ep);
            st_release_sys_u64(peer_sig, ep);
        }
        return last ? gridDim.x : 0u;
    }
}

template <bool kMulti, bool kP2P>
__device__ __forceinline__ bool exchange_wait(uint64_t ep, uint32_t arrived, uint64_t* my_sig, uint64_t* local_ready,
                                              const uint32_t* abort_flag, uint32_t* timeout_flag) {
    if constexpr (!kMulti || kP2P) {
        return spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
    } else if (arrived == gridDim.x) {
        if (!spin_wait_sig(my_sig, ep, abort_flag, timeout_flag)) return false;
        st_release_gpu_u64(local_ready, ep);
        return true;
    } else {
        if (!spin_wait_gpu_sig(local_ready, ep, abort_flag, timeout_flag)) return false;
        (void) ld_acquire_sys_u64(my_sig);
        return true;
    }
    return true;
}

template <bool kMulti, bool kP2P>
__device__ __forceinline__ bool exchange(uint64_t ep, uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                                         uint32_t* arrive_cnt, uint64_t* local_ready, const uint32_t* abort_flag,
                                         uint32_t* timeout_flag) {
    const uint32_t arrived = exchange_signal<kMulti>(ep, my_epoch, peer_sig, arrive_cnt);
    return exchange_wait<kMulti, kP2P>(ep, arrived, my_sig, local_ready, abort_flag, timeout_flag);
}

// The epoch this exchange runs under (thread 0 only): the single-block form owns the counter, the multi-block form reads
// it and lets the last block to arrive advance it.
template <bool kMulti>
__device__ __forceinline__ uint64_t next_epoch(uint64_t* my_epoch) {
    if constexpr (!kMulti) {
        const uint64_t ep = *my_epoch + 1;
        *my_epoch = ep;
        return ep;
    } else {
        return *reinterpret_cast<const volatile uint64_t*>(my_epoch) + 1;
    }
}

struct SyncArgs {
    float* my_recv;
    float* peer_recv;
    int stride;
    int rank;
    uint64_t* my_epoch;
    uint64_t* my_sig;
    uint64_t* peer_sig;
    uint32_t* arrive_cnt;
    uint64_t* local_ready;
    const uint32_t* abort_flag;
    uint32_t* timeout_flag;
    uint64_t* my_words;
    uint64_t* peer_words;
    unsigned long long* tpseg = nullptr;
    unsigned long long* tpseg_n = nullptr;
};

static unsigned long long* g_tpseg_mapped = nullptr;
static unsigned long long* g_tpseg_n_mapped = nullptr;
SyncArgs sync_args(const TpSync& s) {
    SyncArgs sa{s.my_recv_f32, s.peer_recv_f32, s.max_f32_elems, s.rank, s.my_epoch, s.my_sig, s.peer_sig,
                s.arrive_cnt, s.local_ready, s.d_abort, s.d_timeout, s.my_words, s.peer_words};
    static const bool tpseg_on = std::getenv("BASALT_TP_TIMING") != nullptr;
    if (tpseg_on) { sa.tpseg = g_tpseg_mapped; sa.tpseg_n = g_tpseg_n_mapped; }
    return sa;
}

}  // namespace
}  // namespace basalt::models::mistral5
