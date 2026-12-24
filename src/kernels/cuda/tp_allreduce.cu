// src/kernels/cuda/tp_allreduce.cu - model-agnostic 2-GPU All-Reduce and the sync pair over P2P or host memory
// (see include/basalt/kernels/tp_allreduce.hpp).
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/kernels/tp_rows.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_sync.cuh"
#include "basalt/core/card_link.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace basalt::kernels {
namespace {

using namespace tp_detail;

// Single-block PUSH FP32 All-Reduce (keeps up to 8 float4 per thread in registers for small decode payloads).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_f32_1blk_kernel(const float* in_local, float* out,
                             float* __restrict__ my_recv_base, float* __restrict__ peer_recv_base,
                             int n_elems, int stride, int rank,
                             uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                             const uint32_t* abort_flag, uint32_t* timeout_flag) {
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    // the counter is read only after the grid before is done: a multi-block all-reduce writes it at its end, and
    // this launch may start under that grid's tail (PDL)
    pdl_wait();
    if (tid == 0) {
        const uint64_t ep = *my_epoch + 1;
        *my_epoch = ep;
        s_ep = ep;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));

    const int n_vec = n_elems >> 2;
    const float4* in_v = reinterpret_cast<const float4*>(in_local);
    float4* peer_v = reinterpret_cast<float4*>(peer_recv_base + (size_t) slot * (size_t) stride);
    const float4* my_v = reinterpret_cast<const float4*>(my_recv_base + (size_t) slot * (size_t) stride);
    float4* out_v = reinterpret_cast<float4*>(out);

    float4 reg[8];
    int r_idx = 0;
    for (int i = tid; i < n_vec; i += kThreads) {
        const float4 v = in_v[i];
        if (r_idx < 8) reg[r_idx++] = v;
        st_wt_v4_f32(peer_v + i, v);
    }

    __syncthreads();
    // Single resident CTA: trigger PDL before spinning on the peer so downstream kernels (e.g., HC FP8 mix) can
    // stage constant weights during the PCIe wait; they still block at pdl_wait() before reading `out`.
    pdl_launch_dependents();
    bool ok = true;
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u64(peer_sig, ep);
        ok = spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
    }
    if (__syncthreads_or(!ok)) return;

    r_idx = 0;
    for (int i = tid; i < n_vec; i += kThreads) {
        const float4 a = (r_idx < 8) ? reg[r_idx++] : in_v[i];
        const float4 b = ld_cg_v4_f32(my_v + i);
        float4 res;
        if (rank == 0) {
            res.x = a.x + b.x; res.y = a.y + b.y; res.z = a.z + b.z; res.w = a.w + b.w;
        } else {
            res.x = b.x + a.x; res.y = b.y + a.y; res.z = b.z + a.z; res.w = b.w + a.w;
        }
        out_v[i] = res;
    }
}

// One-warp PUSH FP32 all-max of up to 64 floats in place (both ranks take fmaxf(rank 0's, rank 1's) in that order).
__global__ void __launch_bounds__(32)
tp_allmax_f32_kernel(float* __restrict__ buf, float* __restrict__ my_recv_base, float* __restrict__ peer_recv_base,
                     int n_elems, int stride, int rank, uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                     const uint32_t* abort_flag, uint32_t* timeout_flag) {
    pdl_wait();
    const int tid = threadIdx.x;
    uint64_t ep = 0;
    if (tid == 0) {
        ep = *my_epoch + 1;
        *my_epoch = ep;
    }
    ep = __shfl_sync(0xffffffffu, ep, 0);
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));
    float* peer = peer_recv_base + (size_t) slot * (size_t) stride;
    const float* mine = my_recv_base + (size_t) slot * (size_t) stride;
    float v[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = tid + 32 * j;
        v[j] = i < n_elems ? buf[i] : 0.0f;
        if (i < n_elems) __stwt(peer + i, v[j]);
    }
    __syncwarp();
    pdl_launch_dependents();
    bool ok = true;
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u64(peer_sig, ep);
        ok = spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
    }
    if (!__all_sync(0xffffffffu, ok)) return;
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = tid + 32 * j;
        if (i >= n_elems) continue;
        const float o = __ldcg(mine + i);
        buf[i] = rank == 0 ? fmaxf(v[j], o) : fmaxf(o, v[j]);
    }
}

// Multi-block PUSH FP32 All-Reduce for larger payloads (and PDL-enabled small payloads with register caching).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_f32_multi_kernel(const float* in_local, float* out,
                              float* __restrict__ my_recv_base, float* __restrict__ peer_recv_base,
                              int n_elems, int stride, int rank,
                              uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                              uint32_t* arrive_cnt, uint64_t* local_ready,
                              const uint32_t* abort_flag, uint32_t* timeout_flag) {
    pdl_wait();
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * kThreads + tid;
    const int gstride = gridDim.x * kThreads;
    if (tid == 0) {
        s_ep = *reinterpret_cast<const volatile uint64_t*>(my_epoch) + 1;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));

    const int n_vec = n_elems >> 2;
    const float4* in_v = reinterpret_cast<const float4*>(in_local);
    float4* peer_v = reinterpret_cast<float4*>(peer_recv_base + (size_t) slot * (size_t) stride);
    const float4* my_v = reinterpret_cast<const float4*>(my_recv_base + (size_t) slot * (size_t) stride);
    float4* out_v = reinterpret_cast<float4*>(out);

    float4 reg[4];
    int r_idx = 0;
    for (int i = gtid; i < n_vec; i += gstride) {
        const float4 v = in_v[i];
        if (r_idx < 4) reg[r_idx++] = v;
        st_wt_v4_f32(peer_v + i, v);
    }

    __syncthreads();
    bool ok = true;
    if (tid == 0) {
        if (last_arrival(arrive_cnt, gridDim.x)) {
            *my_epoch = ep;
            st_release_sys_u64(peer_sig, ep);
            ok = spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
            if (ok) st_release_gpu_u64(local_ready, ep);
        } else {
            // Only a successful wait releases local_ready. Keep the system
            // acquire for the mapped inbox without testing the epoch twice.
            ok = spin_wait_gpu_sig(local_ready, ep, abort_flag, timeout_flag);
            if (ok) (void) ld_acquire_sys_u64(my_sig);
        }
    }
    const bool failed = __syncthreads_or(!ok);
    pdl_launch_dependents();
    if (failed) return;

    r_idx = 0;
    for (int i = gtid; i < n_vec; i += gstride) {
        const float4 a = (r_idx < 4) ? reg[r_idx++] : in_v[i];
        const float4 b = ld_cg_v4_f32(my_v + i);
        float4 res;
        if (rank == 0) {
            res.x = a.x + b.x; res.y = a.y + b.y; res.z = a.z + b.z; res.w = a.w + b.w;
        } else {
            res.x = b.x + a.x; res.y = b.y + a.y; res.z = b.z + a.z; res.w = b.w + a.w;
        }
        out_v[i] = res;
    }
}

struct TpDmaBarrier {
    // Separate cache lines per rank avoid false sharing between the two host threads across the three rendezvous
    // (`sent`, `posted`, `summed`) of each sliced prompt all-reduce epoch.
    struct alignas(64) Rank {
        std::atomic<uint64_t> sent{0};
        std::atomic<uint64_t> posted{0};
        std::atomic<uint64_t> summed{0};   // each rank queued this epoch's pushes (recorded sl_push_ev)
    } r[2];
};

// both ranks' host threads at epoch `ep` of `field`; false when the sync was aborted
bool rendezvous(TpDmaBarrier& bar, std::atomic<uint64_t> TpDmaBarrier::Rank::*field, int rank, uint64_t ep,
                const uint32_t* h_abort) {
    (bar.r[rank].*field).store(ep, std::memory_order_release);
    while ((bar.r[1 - rank].*field).load(std::memory_order_acquire) < ep) {
        if (h_abort != nullptr && *reinterpret_cast<const volatile uint32_t*>(h_abort) != 0u) return false;
        std::this_thread::yield();
    }
    return true;
}

// the sliced all-reduce's sum of this rank's columns of a slice: rank 0's partial plus rank 1's in FP32 (on both
// ranks), rounded to BF16 once, into this rank's rows.  Rows [nr] of `row_elems`, this rank's columns [c0, c0 + h),
// four at a time.  Every access is local VRAM: the copy engine moves the sums to the peer, so no store waits on the link.
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_sliced_sum_kernel(const float* __restrict__ in_local, const float* __restrict__ recv,
                     uint16_t* __restrict__ out16, int nr, int row_elems, int c0, int h, int rank) {
    const int hv = h >> 2;
    for (int row = (int) blockIdx.x; row < nr; row += (int) gridDim.x) {
        const int64_t row_off = (int64_t) row * row_elems + c0;
        const int64_t recv_off = (int64_t) row * h;
        for (int vi = (int) threadIdx.x; vi < hv; vi += kThreads) {
            const int col = vi << 2;
            const int64_t at = row_off + col;
            const float4 a = *reinterpret_cast<const float4*>(in_local + at);
            const float4 b = ld_cg_v4_f32(reinterpret_cast<const float4*>(recv + recv_off + col));
            const float4 r0 = rank == 0 ? a : b, r1 = rank == 0 ? b : a;
            const __nv_bfloat162 lo = __floats2bfloat162_rn(r0.x + r1.x, r0.y + r1.y);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(r0.z + r1.z, r0.w + r1.w);
            const uint2 v = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
            *reinterpret_cast<uint2*>(out16 + at) = v;
        }
    }
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_sliced_sum_f32_kernel(const float* __restrict__ in_local, const float* __restrict__ recv,
                         float* __restrict__ out32, int nr, int row_elems, int c0, int h, int rank) {
    const int hv = h >> 2;
    for (int row = (int) blockIdx.x; row < nr; row += (int) gridDim.x) {
        const int64_t row_off = (int64_t) row * row_elems + c0;
        const int64_t recv_off = (int64_t) row * h;
        for (int vi = (int) threadIdx.x; vi < hv; vi += kThreads) {
            const int col = vi << 2;
            const int64_t at = row_off + col;
            const float4 a = *reinterpret_cast<const float4*>(in_local + at);
            const float4 b = ld_cg_v4_f32(reinterpret_cast<const float4*>(recv + recv_off + col));
            const float4 r0 = rank == 0 ? a : b, r1 = rank == 0 ? b : a;
            *reinterpret_cast<float4*>(out32 + at) = make_float4(r0.x + r1.x, r0.y + r1.y, r0.z + r1.z, r0.w + r1.w);
        }
    }
}

// the FP32 all-gather variant's begin: per slice, the reduce-scatter's `posted` rendezvous, then the sum and push
bool sliced_begin_f32_impl(const float* in_local, float* out, float* my_recv_ag, float* peer_recv_ag,
                       int rows, int row_elems, int slices, const TpSync& sync, void* stream,
                       const std::function<void(int r0, int nr)>& produce) {
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStream_t cp = static_cast<cudaStream_t>(sync.sl_copy);
    cudaStream_t ss = static_cast<cudaStream_t>(sync.sl_sum);
    auto* bar = static_cast<TpDmaBarrier*>(sync.dma_bar);
    const uint64_t ep = ++sync.sl_epoch;
    auto slice_bounds = [&](int s, int& r0, int& nr) {
        r0 = (int) ((int64_t) rows * s / slices);
        nr = (int) ((int64_t) rows * (s + 1) / slices) - r0;
    };
    for (int s = 0; s < slices; ++s) {
        if (produce) {
            int r0 = 0, nr = 0;
            slice_bounds(s, r0, nr);
            produce(r0, nr);
        }
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_in_ev[s]), cs);
    }
    if (!rendezvous(*bar, &TpDmaBarrier::Rank::sent, sync.rank, ep, sync.h_abort)) return false;
    cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.peer_sl_used_ev), 0);
    cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_used_ev), 0);
    const int h = row_elems / 2;
    const size_t my_c0 = (size_t) sync.rank * (size_t) h;
    const size_t peer_c0 = (size_t) (1 - sync.rank) * (size_t) h;
    auto enqueue_push = [&](int sl) {
        int r0 = 0, nr = 0;
        slice_bounds(sl, r0, nr);
        const size_t off = (size_t) r0 * (size_t) row_elems;
        const size_t half_off = (size_t) r0 * (size_t) h;
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_sum_ev[sl]), 0);
        cudaMemcpy2DAsync(peer_recv_ag + half_off, (size_t) h * sizeof(float), out + off + my_c0,
                          (size_t) row_elems * sizeof(float), (size_t) h * sizeof(float), (size_t) nr,
                          cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_push_ev[sl]), cp);
    };
    for (int s = 0; s < slices; ++s) {
        int r0 = 0, nr = 0;
        slice_bounds(s, r0, nr);
        const size_t off = (size_t) r0 * (size_t) row_elems;
        const size_t src_off = off + peer_c0;
        const size_t half_off = (size_t) r0 * (size_t) h;
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaMemcpy2DAsync(sync.peer_recv_sl + half_off, (size_t) h * sizeof(float), in_local + src_off,
                          (size_t) row_elems * sizeof(float), (size_t) h * sizeof(float), (size_t) nr,
                          cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sent_ev[s]), cp);
        if (s > 0) enqueue_push(s - 1);
        const uint64_t post_ep = ep * (uint64_t) TpSync::kMaxSlices + (uint64_t) (s + 1);
        if (!rendezvous(*bar, &TpDmaBarrier::Rank::posted, sync.rank, post_ep, sync.h_abort)) return false;
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.peer_sl_sent_ev[s]), 0);
        const int blocks = std::max(1, std::min(256, nr));
        const float* recv = sync.my_recv_sl + half_off;
        if (sync.sl_stage != nullptr) {
            float* const st = sync.sl_stage + half_off;
            cudaMemcpyAsync(st, recv, (size_t) nr * (size_t) h * sizeof(float), cudaMemcpyDefault, ss);
            recv = st;
        }
        tp_sliced_sum_f32_kernel<256><<<blocks, 256, 0, ss>>>(in_local + off, recv, out + off,
                                                              nr, row_elems, sync.rank * h, h, sync.rank);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), ss);
    }
    enqueue_push(slices - 1);
    if (!rendezvous(*bar, &TpDmaBarrier::Rank::summed, sync.rank, ep, sync.h_abort)) return false;
    cudaStream_t as = static_cast<cudaStream_t>(sync.sl_ag);
    cudaStreamWaitEvent(as, static_cast<cudaEvent_t>(sync.sl_used_ev), 0);
    for (int s = 0; s < slices; ++s) {
        int r0 = 0, nr = 0;
        slice_bounds(s, r0, nr);
        const size_t pc = (size_t) r0 * (size_t) row_elems + peer_c0;
        const size_t half_off = (size_t) r0 * (size_t) h;
        cudaStreamWaitEvent(as, static_cast<cudaEvent_t>(sync.peer_sl_push_ev[s]), 0);
        cudaMemcpy2DAsync(out + pc, (size_t) row_elems * sizeof(float), my_recv_ag + half_off,
                          (size_t) h * sizeof(float), (size_t) h * sizeof(float), (size_t) nr,
                          cudaMemcpyDefault, as);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_ag_ev[s]), as);
    }
    return true;
}

}  // namespace

bool tp_link_choose(int dev0, int dev1, const std::string& force, TpLink& link, std::string& err) {
    if (force == "host") {
        link = TpLink::Host;
        return true;
    }
    const bool c01 = basalt::core::can_access_peer(dev0, dev1);
    const bool c10 = basalt::core::can_access_peer(dev1, dev0);
    const bool p2p = c01 && c10;
    if (force == "p2p") {
        if (!p2p) {
            err = "--diag-tensor-link p2p: no verified peer access both ways between GPU " + std::to_string(dev0) +
                  " and GPU " + std::to_string(dev1) + " (" + std::to_string((int) c01) + "/" + std::to_string((int) c10) + ")";
            return false;
        }
        link = TpLink::P2P;
    } else {
        link = p2p ? TpLink::P2P : TpLink::Host;
    }
    return true;
}

const char* tp_link_name(TpLink link) { return link == TpLink::P2P ? "P2P" : "host memory"; }

// The pair's buffers.  Both links: the abort and timeout words in mapped host memory, each rank's counters
// (my_epoch, arrive_cnt, local_ready, head_epoch, head_arrive, rank 0's head scratch) in its own VRAM.  The mailboxes
// and flags a rank's peer writes (my_sig, head_sig, my_recv_f32, my_recv_sl, rank 0's my_head_topk): with P2P in the rank's own
// VRAM, the peer writing through peer access; with host memory in one mapped pinned region both cards address.
// dev0 == dev1 puts both ranks on one card (the parity test runs the P2P layout that way on a pair without peer access).
bool tp_sync_alloc(TpSync pair[2], int dev0, int dev1, int max_f32_elems, int64_t sliced_elems, TpLink link,
                   std::string& err, bool sliced_f32, bool packed) {
    pair[0] = TpSync{};
    pair[1] = TpSync{};
    if (max_f32_elems < 0 || (max_f32_elems & 3) != 0) {
        err = "tp_sync_alloc: FP32 inbox capacity must be a nonnegative multiple of four";
        return false;
    }
    if (dev0 < 0 || dev1 < 0) {
        err = "tp_sync_alloc: requires two CUDA devices";
        return false;
    }
    const bool host = link == TpLink::Host;
    const bool prompt = sliced_elems > 0;
    const bool head = !prompt && max_f32_elems >= 65536;   // the verifier's pair: rank 0's head top-k inbox
    auto up = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    const size_t f32_bytes = max_f32_elems > 0 ? up((size_t) TpSync::kSlots * (size_t) max_f32_elems * sizeof(float)) : 0;
    // Each rank only receives its own half of every row (h = row_elems / 2), packed contiguously [rows][h].
    const size_t sl_half_elems = prompt ? (size_t) (sliced_elems / 2) : 0;
    // (a packed pair: the peer's whole partial, 25/16 bytes an element as tp_row_bytes counts them, and nothing gathered)
    const size_t sl_bytes = !prompt ? 0 : up(packed ? (size_t) sliced_elems * 25 / 16 : sl_half_elems * sizeof(float));
    const size_t ag_bytes = prompt && !packed && !sliced_f32 ? up(sl_half_elems * sizeof(uint16_t)) : 0;
    const size_t ag_f32_bytes = prompt && !packed && sliced_f32 ? up(sl_half_elems * sizeof(float)) : 0;
    const size_t topk_bytes = head ? up((size_t) TpSync::kSlots * TpSync::kHeadMaxT * TpSync::kHeadSub * TpSync::kHeadMaxK *
                                        sizeof(uint64_t)) : 0;
    // [abort][timeout][sig0][sig1][hsig0][hsig1] 256 B each; with host memory then inbox 0, inbox 1, rank 0's top-k,
    // sliced areas 0, 1, gathered areas 0, 1 (BF16, or FP32 with `sliced_f32`)
    const size_t words = 6 * 256;
    const size_t total =
        words + (host ? 2 * f32_bytes + topk_bytes + 2 * sl_bytes + 2 * ag_bytes + 2 * ag_f32_bytes : 0);
    uint8_t* h = nullptr;
    {
        const basalt::core::OnDevice on(dev0);
        if (cudaHostAlloc((void**) &h, total, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tp_sync_alloc: cannot pin " + std::to_string(total >> 20) + " MiB of host memory for the link";
            return false;
        }
    }
    std::memset(h, 0, total);
    uint8_t* const f32_h[2] = {h + words, h + words + f32_bytes};
    uint8_t* const topk_h = h + words + 2 * f32_bytes;
    uint8_t* const sl_h[2] = {topk_h + topk_bytes, topk_h + topk_bytes + sl_bytes};
    uint8_t* const ag_h[2] = {sl_h[1] + sl_bytes, sl_h[1] + sl_bytes + ag_bytes};
    uint8_t* const ag32_h[2] = {ag_h[1] + ag_bytes, ag_h[1] + ag_bytes + ag_f32_bytes};

    const int devs[2] = {dev0, dev1};
    bool ok = true;
    for (int r = 0; r < 2 && ok; ++r) {
        const basalt::core::OnDevice on(devs[r]);
        if (!host && dev0 != dev1) {
            if (!basalt::core::enable_peer_access_pair(devs[r], devs[1 - r])) {
                err = "tp_sync_alloc: verified peer access unavailable between GPU " + std::to_string(devs[r]) +
                      " and GPU " + std::to_string(devs[1 - r]);
                ok = false;
                break;
            }
        }
        auto dp = [&](void* hp) -> void* {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, hp, 0) != cudaSuccess) { ok = false; return nullptr; }
            return d;
        };
        TpSync& s = pair[r];
        s.dev = devs[r];
        s.rank = r;
        s.link = link;
        s.max_f32_elems = max_f32_elems;
        s.sl_elems = sliced_elems;
        s.h_region = h;
        s.h_abort = reinterpret_cast<uint32_t*>(h);
        s.h_timeout = reinterpret_cast<uint32_t*>(h + 256);
        s.d_abort = static_cast<uint32_t*>(dp(h));
        s.d_timeout = static_cast<uint32_t*>(dp(h + 256));
        if (host) {
            s.my_sig = static_cast<uint64_t*>(dp(h + (2 + r) * 256));
            s.head_sig = static_cast<uint64_t*>(dp(h + (4 + r) * 256));
            if (max_f32_elems > 0) s.my_recv_f32 = static_cast<float*>(dp(f32_h[r]));
            if (prompt) s.my_recv_sl = static_cast<float*>(dp(sl_h[r]));
            if (ag_bytes > 0) s.my_recv_ag = static_cast<uint16_t*>(dp(ag_h[r]));
            if (ag_f32_bytes > 0) {   // the BF16 view aliases the FP32 all-gather area
                s.my_recv_ag_f32 = static_cast<float*>(dp(ag32_h[r]));
                s.my_recv_ag = reinterpret_cast<uint16_t*>(s.my_recv_ag_f32);
            }
            // the sums read the peer's partial from VRAM: a kernel reading host memory holds its SMs for the link's
            // latency, a copy holds none
            if (prompt) ok = ok && cudaMalloc(&s.sl_stage, sl_bytes) == cudaSuccess;
            if (head && r == 0) s.my_head_topk = static_cast<uint64_t*>(dp(topk_h));
        } else {
            ok = ok && cudaMalloc(&s.my_sig, sizeof(uint64_t)) == cudaSuccess &&
                 cudaMalloc(&s.head_sig, sizeof(uint64_t)) == cudaSuccess &&
                 cudaMemset(s.my_sig, 0, sizeof(uint64_t)) == cudaSuccess &&
                 cudaMemset(s.head_sig, 0, sizeof(uint64_t)) == cudaSuccess;
            if (ok && max_f32_elems > 0)
                ok = cudaMalloc(&s.my_recv_f32, f32_bytes) == cudaSuccess && cudaMemset(s.my_recv_f32, 0, f32_bytes) == cudaSuccess;
            if (ok && prompt) {
                ok = cudaMalloc(&s.my_recv_sl, sl_bytes) == cudaSuccess;
                if (ok && ag_bytes > 0) ok = cudaMalloc(&s.my_recv_ag, ag_bytes) == cudaSuccess;
                if (ok && ag_f32_bytes > 0) {
                    ok = cudaMalloc(&s.my_recv_ag_f32, ag_f32_bytes) == cudaSuccess;
                    s.my_recv_ag = reinterpret_cast<uint16_t*>(s.my_recv_ag_f32);
                }
            }
            if (ok && head && r == 0)
                ok = cudaMalloc(&s.my_head_topk, topk_bytes) == cudaSuccess &&
                     cudaMemset(s.my_head_topk, 0, topk_bytes) == cudaSuccess;
        }
        ok = ok &&
             cudaMalloc(&s.my_epoch, sizeof(uint64_t)) == cudaSuccess &&
             cudaMalloc(&s.arrive_cnt, sizeof(uint32_t)) == cudaSuccess &&
             cudaMalloc(&s.local_ready, sizeof(uint64_t)) == cudaSuccess &&
             cudaMalloc(&s.head_epoch, sizeof(uint64_t)) == cudaSuccess &&
             cudaMalloc(&s.head_arrive, sizeof(uint32_t)) == cudaSuccess &&
             cudaMemset(s.my_epoch, 0, sizeof(uint64_t)) == cudaSuccess &&
             cudaMemset(s.arrive_cnt, 0, sizeof(uint32_t)) == cudaSuccess &&
             cudaMemset(s.local_ready, 0, sizeof(uint64_t)) == cudaSuccess &&
             cudaMemset(s.head_epoch, 0, sizeof(uint64_t)) == cudaSuccess &&
             cudaMemset(s.head_arrive, 0, sizeof(uint32_t)) == cudaSuccess;
        if (ok && prompt && packed) ok = cudaMalloc(&s.sl_send, sl_bytes) == cudaSuccess;
        if (ok && prompt) {   // the sliced all-reduce: its copy stream and events
            const auto event = [&](void*& slot_ev) {
                cudaEvent_t ev = nullptr;
                ok = ok && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
                slot_ev = ev;
            };
            cudaStream_t cs = nullptr, ss = nullptr, as = nullptr, ps = nullptr;
            ok = ok && cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&ss, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&as, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&ps, cudaStreamNonBlocking) == cudaSuccess;
            s.sl_copy = cs;
            s.sl_sum = ss;
            s.sl_ag = as;
            s.sl_push = ps;
            event(s.sl_used_ev);
            for (int sl = 0; sl < TpSync::kMaxSlices; ++sl) {
                event(s.sl_in_ev[sl]);
                event(s.sl_sent_ev[sl]);
                event(s.sl_sum_ev[sl]);
                event(s.sl_push_ev[sl]);
                event(s.sl_ag_ev[sl]);
            }
        }
        if (ok && r == 0 && head) {
            const size_t r0_bytes = (size_t) TpSync::kHeadMaxT * TpSync::kHeadSub * sizeof(uint64_t);
            const size_t arr_bytes = (size_t) TpSync::kHeadMaxT * sizeof(uint32_t);
            ok = cudaMalloc(&s.head_r0_arg, r0_bytes) == cudaSuccess &&
                 cudaMalloc(&s.head_row_arr, arr_bytes) == cudaSuccess &&
                 cudaMemset(s.head_r0_arg, 0, r0_bytes) == cudaSuccess &&
                 cudaMemset(s.head_row_arr, 0, arr_bytes) == cudaSuccess;
        }
        if (ok) ok = cudaDeviceSynchronize() == cudaSuccess;
        if (!ok && err.empty())
            err = std::string("tp_sync_alloc: CUDA") + std::to_string(devs[r]) + " allocation failed: " +
                  cudaGetErrorString(cudaGetLastError());
    }
    if (!ok) {
        if (pair[0].h_region == nullptr && pair[1].h_region == nullptr) cudaFreeHost(h);
        tp_sync_free(pair);
        return false;
    }
    TpDmaBarrier* bar = prompt ? new TpDmaBarrier() : nullptr;
    for (int r = 0; r < 2; ++r) {
        pair[r].peer_dev = devs[1 - r];
        pair[r].peer_sig = pair[1 - r].my_sig;
        pair[r].peer_recv_f32 = pair[1 - r].my_recv_f32;
        pair[r].peer_recv_sl = pair[1 - r].my_recv_sl;
        pair[r].peer_recv_ag = pair[1 - r].my_recv_ag;
        pair[r].peer_recv_ag_f32 = pair[1 - r].my_recv_ag_f32;
        pair[r].dma_bar = bar;
        for (int sl = 0; sl < TpSync::kMaxSlices; ++sl) {
            pair[r].peer_sl_sent_ev[sl] = pair[1 - r].sl_sent_ev[sl];
            pair[r].peer_sl_push_ev[sl] = pair[1 - r].sl_push_ev[sl];
        }
        pair[r].peer_sl_used_ev = pair[1 - r].sl_used_ev;
        pair[r].peer_head_sig = pair[1 - r].head_sig;
        pair[r].peer_head_topk = pair[1 - r].my_head_topk;
    }
    return true;
}

void tp_sync_free(TpSync pair[2]) {
    uint8_t* h = pair[0].h_region ? pair[0].h_region : pair[1].h_region;
    if (h) *reinterpret_cast<volatile uint32_t*>(h) = 1u;   // abort: no kernel spins past this
    std::atomic_thread_fence(std::memory_order_seq_cst);
    TpDmaBarrier* bar = static_cast<TpDmaBarrier*>(pair[0].dma_bar ? pair[0].dma_bar : pair[1].dma_bar);
    for (int r = 0; r < 2; ++r) {
        if (pair[r].dev >= 0) {
            const basalt::core::OnDevice on(pair[r].dev);
            (void) cudaDeviceSynchronize();
            if (pair[r].sl_copy) cudaStreamDestroy(static_cast<cudaStream_t>(pair[r].sl_copy));
            if (pair[r].sl_sum) cudaStreamDestroy(static_cast<cudaStream_t>(pair[r].sl_sum));
            if (pair[r].sl_ag) cudaStreamDestroy(static_cast<cudaStream_t>(pair[r].sl_ag));
            if (pair[r].sl_push) cudaStreamDestroy(static_cast<cudaStream_t>(pair[r].sl_push));
            if (pair[r].sl_used_ev) cudaEventDestroy(static_cast<cudaEvent_t>(pair[r].sl_used_ev));
            for (int sl = 0; sl < TpSync::kMaxSlices; ++sl)
                for (void* ev : {pair[r].sl_in_ev[sl], pair[r].sl_sent_ev[sl], pair[r].sl_sum_ev[sl],
                                  pair[r].sl_push_ev[sl], pair[r].sl_ag_ev[sl]})
                    if (ev) cudaEventDestroy(static_cast<cudaEvent_t>(ev));
            if (pair[r].link == TpLink::P2P) {   // with host memory these live in the region
                if (pair[r].my_sig) cudaFree(pair[r].my_sig);
                if (pair[r].head_sig) cudaFree(pair[r].head_sig);
                if (pair[r].my_recv_f32) cudaFree(pair[r].my_recv_f32);
                if (pair[r].my_recv_sl) cudaFree(pair[r].my_recv_sl);
                if (pair[r].my_recv_ag_f32) cudaFree(pair[r].my_recv_ag_f32);   // my_recv_ag aliases it
                else if (pair[r].my_recv_ag) cudaFree(pair[r].my_recv_ag);
                if (pair[r].my_head_topk) cudaFree(pair[r].my_head_topk);
            }
            if (pair[r].sl_stage) cudaFree(pair[r].sl_stage);
            if (pair[r].sl_send) cudaFree(pair[r].sl_send);
            if (pair[r].my_epoch) cudaFree(pair[r].my_epoch);
            if (pair[r].arrive_cnt) cudaFree(pair[r].arrive_cnt);
            if (pair[r].local_ready) cudaFree(pair[r].local_ready);
            if (pair[r].head_epoch) cudaFree(pair[r].head_epoch);
            if (pair[r].head_arrive) cudaFree(pair[r].head_arrive);
            if (pair[r].head_r0_arg) cudaFree(pair[r].head_r0_arg);
            if (pair[r].head_row_arr) cudaFree(pair[r].head_row_arr);
        }
        pair[r] = TpSync{};
    }
    if (h) cudaFreeHost(h);
    delete bar;
}

void tp_sync_abort(const TpSync& sync) {
    if (sync.h_abort != nullptr) {
        *reinterpret_cast<volatile uint32_t*>(sync.h_abort) = 1u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
}

bool tp_sync_timed_out(const TpSync& sync) {
    return (sync.h_timeout != nullptr && *reinterpret_cast<const volatile uint32_t*>(sync.h_timeout) != 0u) ||
           (sync.h_abort != nullptr && *reinterpret_cast<const volatile uint32_t*>(sync.h_abort) != 0u);
}

bool tp_sync_recover(TpSync pair[2], int wait_ms, std::string& err) {
    if (!tp_sync_timed_out(pair[0]) && !tp_sync_timed_out(pair[1])) return true;
    tp_sync_abort(pair[0]);
    // both cards drain on a thread of their own, so a card that never finishes cannot hold the caller
    struct Drain {
        std::atomic<int> done{0};
        cudaError_t e[2] = {cudaSuccess, cudaSuccess};
        int dev[2];
    };
    auto* d = new Drain;   // left to the thread if it outlives the wait
    d->dev[0] = pair[0].dev;
    d->dev[1] = pair[1].dev;
    std::thread([d] {
        for (int r = 0; r < 2; ++r) {
            const basalt::core::OnDevice on(d->dev[r]);
            d->e[r] = cudaDeviceSynchronize();
        }
        if (d->done.exchange(1) == 2) delete d;
    }).detach();
    const auto t0 = std::chrono::steady_clock::now();
    while (d->done.load() == 0 &&
           std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(wait_ms))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (d->done.exchange(2) == 0) {
        err = "the cards did not finish within " + std::to_string(wait_ms) + " ms after an all-reduce timed out";
        return false;
    }
    const cudaError_t e0 = d->e[0], e1 = d->e[1];
    delete d;
    if (e0 != cudaSuccess || e1 != cudaSuccess) {
        err = std::string("a card failed after an all-reduce timed out: ") +
              cudaGetErrorString(e0 != cudaSuccess ? e0 : e1);
        return false;
    }
    bool ok = true;
    for (int r = 0; r < 2; ++r) {
        TpSync& s = pair[r];
        const basalt::core::OnDevice on(s.dev);
        auto zero = [&](void* p, size_t b) { if (p != nullptr) ok = ok && cudaMemset(p, 0, b) == cudaSuccess; };
        zero(s.my_epoch, sizeof(uint64_t));
        zero(s.arrive_cnt, sizeof(uint32_t));
        zero(s.local_ready, sizeof(uint64_t));
        zero(s.head_epoch, sizeof(uint64_t));
        zero(s.head_arrive, sizeof(uint32_t));
        zero(s.head_row_arr, (size_t) TpSync::kHeadMaxT * sizeof(uint32_t));
        zero(s.my_head_topk, s.my_head_topk != nullptr && s.rank == 0
                                 ? (size_t) TpSync::kSlots * TpSync::kHeadMaxT * TpSync::kHeadSub * TpSync::kHeadMaxK *
                                       sizeof(uint64_t) : 0);
        zero(s.my_sig, sizeof(uint64_t));
        zero(s.head_sig, sizeof(uint64_t));
        ok = ok && cudaDeviceSynchronize() == cudaSuccess;
        s.sl_epoch = 0;
    }
    if (auto* bar = static_cast<TpDmaBarrier*>(pair[0].dma_bar)) {
        for (int r = 0; r < 2; ++r) {
            bar->r[r].sent = 0;
            bar->r[r].posted = 0;
            bar->r[r].summed = 0;
        }
    }
    if (!ok) {
        err = std::string("the link's counters could not be reset: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *reinterpret_cast<volatile uint32_t*>(pair[0].h_timeout) = 0u;
    *reinterpret_cast<volatile uint32_t*>(pair[0].h_abort) = 0u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return true;
}

void tp_allreduce_f32(const float* in_local, float* out, int n_elems, const TpSync& sync, void* stream) {
    if (n_elems <= 0) return;
    if ((n_elems & 3) != 0 || sync.max_f32_elems <= 0 || sync.my_recv_f32 == nullptr) {
        basalt::log::error("basalt tp", "tp_allreduce_f32: invalid n_elems=%d (max %d)", n_elems, sync.max_f32_elems);
        std::exit(1);
    }
    if (n_elems > sync.max_f32_elems) {   // in inbox-sized pieces
        const int cap = sync.max_f32_elems & ~3;
        for (int off = 0; off < n_elems; off += cap)
            tp_allreduce_f32(in_local + off, out + off, std::min(cap, n_elems - off), sync, stream);
        return;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (n_elems <= 16384) {
        launch_pdl(tp_allreduce_f32_1blk_kernel<512>, dim3(1), dim3(512), 0, cs,
                   in_local, out, sync.my_recv_f32, sync.peer_recv_f32,
                   n_elems, sync.max_f32_elems, sync.rank,
                   sync.my_epoch, sync.my_sig, sync.peer_sig, sync.d_abort, sync.d_timeout);
    } else {
        const int blocks = n_elems >= 262144 ? 16 : 8;
        launch_pdl(tp_allreduce_f32_multi_kernel<256>, dim3(blocks), dim3(256), 0, cs,
                   in_local, out, sync.my_recv_f32, sync.peer_recv_f32,
                   n_elems, sync.max_f32_elems, sync.rank,
                   sync.my_epoch, sync.my_sig, sync.peer_sig,
                   sync.arrive_cnt, sync.local_ready, sync.d_abort, sync.d_timeout);
    }
}

void tp_allmax_f32(float* buf, int n_elems, const TpSync& sync, void* stream) {
    if (n_elems <= 0) return;
    if (n_elems > kTpAllmaxMax || n_elems > sync.max_f32_elems || sync.my_recv_f32 == nullptr) {
        basalt::log::error("basalt tp", "tp_allmax_f32: invalid n_elems=%d (max %d)", n_elems,
                           std::min(kTpAllmaxMax, sync.max_f32_elems));
        std::exit(1);
    }
    launch_pdl(tp_allmax_f32_kernel, dim3(1), dim3(32), 0, static_cast<cudaStream_t>(stream), buf, sync.my_recv_f32,
               sync.peer_recv_f32, n_elems, sync.max_f32_elems, sync.rank, sync.my_epoch, sync.my_sig, sync.peer_sig,
               sync.d_abort, sync.d_timeout);
}

// ---- the sliced prompt all-reduce (tp_allreduce.hpp).  Per epoch, on each rank's host thread:
//   begin: record `in` complete per slice; rendezvous `sent` (the peer recorded sl_used_ev of the epoch before, so its
//          receive areas are free once that event completes); the copy stream waits for both, then pushes the half of
//          each slice the peer sums into the peer's FP32 area and records sl_sent_ev[s]; rendezvous `posted` (the peer
//          recorded this epoch's sl_sent_ev); the sum stream waits for this rank's sl_used_ev (the sums write `out16`),
//          then per slice for `in` and the peer's sl_sent_ev[s], sums this rank's half into `out16` and records
//          sl_sum_ev[s]; the push stream waits for the peer's sl_used_ev (it writes the peer's BF16 area), then per
//          slice for sl_sum_ev[s], copies this rank's half of `out16` into the peer's BF16 area and records
//          sl_push_ev[s]; rendezvous `summed` (the peer recorded this epoch's sl_push_ev); the all-gather stream waits
//          for this rank's sl_used_ev, then per slice for the peer's sl_push_ev[s], copies the peer's half into
//          `out16` and records sl_ag_ev[s]
//   slice: `stream` waits for sl_sum_ev[s] and sl_ag_ev[s]
//   end:   record sl_used_ev after the caller's reads; the caller's stream waits for this rank's last send and push
// An event is re-recorded only past a rendezvous the other rank reaches after enqueueing its wait on it, and waited
// on only past a rendezvous the other rank reaches after recording it, so every wait sees the record of its own
// epoch.  Everything that crosses the link is a copy (cudaMemcpyDefault): into the peer's VRAM over P2P, or into the
// host region; the sum kernel reads and writes local VRAM only.
bool tp_sliced_fits(const TpSync& sync, int rows, int row_elems) {
    return sync.sl_copy != nullptr && sync.dma_bar != nullptr && sync.my_recv_sl != nullptr &&
           sync.peer_recv_sl != nullptr && sync.my_recv_ag != nullptr && sync.peer_recv_ag != nullptr &&
           sync.peer_dev >= 0 && rows > 0 && row_elems > 0 && (row_elems & 7) == 0 &&
           (int64_t) rows * row_elems <= sync.sl_elems;
}
int tp_sliced_count(int rows) {
    // slices of more than 256 rows: the hc down product (fp8_a8_gemm_f32, fp8_gemm.cu) takes one schedule for every
    // token count above 256, and the token tiling leaves each output's k reduction alone, so its rows come out as an
    // unsliced call's.  Slices of 1024 rows (up to four) overlap more of the PCIe transfer with produce + hc.
    return std::max(1, std::min({rows / 1024, 4, rows / 257}));
}

void tp_sliced_rows(const TpSliced& p, int s, int& r0, int& nr) {
    r0 = (int) ((int64_t) p.rows * s / p.slices);
    nr = (int) ((int64_t) p.rows * (s + 1) / p.slices) - r0;
}

TpSliced tp_sliced_begin(const float* in_local, uint16_t* out16, int rows, int row_elems, const TpSync& sync,
                         void* stream, const std::function<void(int r0, int nr)>& produce) {
    TpSliced p;
    p.in = in_local;
    p.out16 = out16;
    p.rows = rows;
    p.row_elems = row_elems;
    p.slices = tp_sliced_count(rows);
    if (!tp_sliced_fits(sync, rows, row_elems)) {
        basalt::log::error("basalt tp", "tp_sliced_begin: %d rows of %d do not fit the receive area", rows, row_elems);
        std::exit(1);
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStream_t cp = static_cast<cudaStream_t>(sync.sl_copy);
    cudaStream_t ss = static_cast<cudaStream_t>(sync.sl_sum);
    auto* bar = static_cast<TpDmaBarrier*>(sync.dma_bar);
    const uint64_t ep = ++sync.sl_epoch;
    for (int s = 0; s < p.slices; ++s) {
        if (produce) {
            int r0 = 0, nr = 0;
            tp_sliced_rows(p, s, r0, nr);
            produce(r0, nr);
        }
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_in_ev[s]), cs);
    }
    if (!rendezvous(*bar, &TpDmaBarrier::Rank::sent, sync.rank, ep, sync.h_abort)) return p;
    cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.peer_sl_used_ev), 0);
    const int h = row_elems / 2;
    const size_t peer_c0 = (size_t) (1 - sync.rank) * (size_t) h;   // the columns the peer sums
    for (int s = 0; s < p.slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_rows(p, s, r0, nr);
        const size_t src_off = (size_t) r0 * (size_t) row_elems + peer_c0;
        const size_t dst_off = (size_t) r0 * (size_t) h;
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaMemcpy2DAsync(sync.peer_recv_sl + dst_off, (size_t) h * sizeof(float), in_local + src_off,
                          (size_t) row_elems * sizeof(float), (size_t) h * sizeof(float), (size_t) nr, cudaMemcpyDefault,
                          cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sent_ev[s]), cp);
    }
    // `posted` counts in slice steps (ep * kMaxSlices + slice), the scale the per-slice variants post on, so the
    // field stays monotonic whichever variants a pair runs; this one posts once, after all its slices
    const uint64_t post_ep = ep * (uint64_t) TpSync::kMaxSlices + (uint64_t) p.slices;
    if (!rendezvous(*bar, &TpDmaBarrier::Rank::posted, sync.rank, post_ep, sync.h_abort)) return p;
    cudaStream_t ps = static_cast<cudaStream_t>(sync.sl_push);
    cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_used_ev), 0);
    cudaStreamWaitEvent(ps, static_cast<cudaEvent_t>(sync.peer_sl_used_ev), 0);
    const size_t my_c0 = (size_t) sync.rank * (size_t) h;   // the columns this rank sums
    for (int s = 0; s < p.slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_rows(p, s, r0, nr);
        const size_t off = (size_t) r0 * (size_t) row_elems;
        const size_t half_off = (size_t) r0 * (size_t) h;
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.peer_sl_sent_ev[s]), 0);
        const int blocks = std::max(1, std::min(256, nr));
        const float* recv = sync.my_recv_sl + half_off;
        if (sync.sl_stage != nullptr) {
            float* const st = sync.sl_stage + half_off;
            cudaMemcpyAsync(st, recv, (size_t) nr * (size_t) h * sizeof(float), cudaMemcpyDefault, ss);
            recv = st;
        }
        tp_sliced_sum_kernel<256><<<blocks, 256, 0, ss>>>(in_local + off, recv, out16 + off,
                                                          nr, row_elems, sync.rank * h, h, sync.rank);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), ss);
        cudaStreamWaitEvent(ps, static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
        cudaMemcpy2DAsync(sync.peer_recv_ag + half_off, (size_t) h * sizeof(uint16_t), out16 + off + my_c0,
                          (size_t) row_elems * sizeof(uint16_t), (size_t) h * sizeof(uint16_t), (size_t) nr,
                          cudaMemcpyDefault, ps);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_push_ev[s]), ps);
    }
    if (!rendezvous(*bar, &TpDmaBarrier::Rank::summed, sync.rank, ep, sync.h_abort)) return p;
    // the peer's sums of its columns into `out16` as each slice's land, beside the caller's work on the slices before
    cudaStream_t as = static_cast<cudaStream_t>(sync.sl_ag);
    cudaStreamWaitEvent(as, static_cast<cudaEvent_t>(sync.sl_used_ev), 0);
    for (int s = 0; s < p.slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_rows(p, s, r0, nr);
        const size_t pc = (size_t) r0 * (size_t) row_elems + peer_c0;
        const size_t half_off = (size_t) r0 * (size_t) h;
        cudaStreamWaitEvent(as, static_cast<cudaEvent_t>(sync.peer_sl_push_ev[s]), 0);
        cudaMemcpy2DAsync(out16 + pc, (size_t) row_elems * sizeof(uint16_t), sync.my_recv_ag + half_off,
                          (size_t) h * sizeof(uint16_t), (size_t) h * sizeof(uint16_t), (size_t) nr,
                          cudaMemcpyDefault, as);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_ag_ev[s]), as);
    }
    p.live = true;
    return p;
}

const uint16_t* tp_sliced_slice(const TpSliced& p, int s, const TpSync& sync, void* stream) {
    int r0 = 0, nr = 0;
    tp_sliced_rows(p, s, r0, nr);
    const size_t off = (size_t) r0 * (size_t) p.row_elems;
    if (!p.live) return p.out16 + off;   // aborted: the run fails at its finish, nothing waits on the link
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_ag_ev[s]), 0);
    return p.out16 + off;
}

void tp_sliced_end(const TpSliced& p, const TpSync& sync, void* stream) {
    if (!p.live) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_used_ev), cs);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sent_ev[p.slices - 1]), 0);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_push_ev[p.slices - 1]), 0);
}


// ---- the packed all-reduce (tp_allreduce.hpp).  Per epoch, on each rank's host thread:
//   begin: per slice, pack its rows into the send area on the caller's stream and record sl_in_ev[s]; rendezvous `sent`
//          (the peer recorded sl_used_ev of the epoch before, so its receive area is free once that event completes);
//          the copy stream waits for both, then pushes each slice's packed rows into the peer's area and records
//          sl_sent_ev[s]; rendezvous `posted` (the peer recorded this epoch's sl_sent_ev); the sum stream waits for this
//          rank's sl_used_ev (the sums write `out16`), then per slice for sl_in_ev[s] and the peer's sl_sent_ev[s], sums
//          both packed partials into `out16` and records sl_sum_ev[s]
//   slice: `stream` waits for sl_sum_ev[s]
//   end:   record sl_used_ev after the caller's reads; the caller's stream waits for this rank's last send, so the next
//          epoch may write the send area
bool tp_packed_fits(const TpSync& sync, int rows, int row_elems) {
    return sync.sl_send != nullptr && sync.sl_copy != nullptr && sync.dma_bar != nullptr && sync.my_recv_sl != nullptr &&
           sync.peer_recv_sl != nullptr && sync.peer_dev >= 0 && rows > 0 && row_elems > 0 && row_elems % 32 == 0 &&
           (int64_t) rows * row_elems <= sync.sl_elems;
}

TpSliced tp_packed_begin(const float* in_local, uint16_t* out16, int rows, int row_elems, const TpSync& sync, void* stream,
                         const std::function<void(int r0, int nr)>& produce) {
    TpSliced p{in_local, out16, rows, row_elems, tp_sliced_count(rows), false};
    if (!tp_packed_fits(sync, rows, row_elems)) {
        basalt::log::error("basalt tp", "tp_packed_begin: %d rows of %d do not fit the receive area", rows, row_elems);
        std::exit(1);
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStream_t cp = static_cast<cudaStream_t>(sync.sl_copy);
    cudaStream_t ss = static_cast<cudaStream_t>(sync.sl_sum);
    const uint64_t ep = ++sync.sl_epoch;
    const size_t rb = tp_row_bytes(row_elems);
    uint8_t* const peer = reinterpret_cast<uint8_t*>(sync.peer_recv_sl);
    for (int s = 0; s < p.slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_rows(p, s, r0, nr);
        if (produce) produce(r0, nr);
        tp_pack_rows(in_local + (size_t) r0 * row_elems, sync.sl_send + (size_t) r0 * rb, nr, row_elems, cs);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_in_ev[s]), cs);
    }
    if (!detail::tp_dma_rendezvous(sync, 0, ep)) return p;
    cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.peer_sl_used_ev), 0);
    for (int s = 0; s < p.slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_rows(p, s, r0, nr);
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaMemcpyAsync(peer + (size_t) r0 * rb, sync.sl_send + (size_t) r0 * rb, (size_t) nr * rb, cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sent_ev[s]), cp);
    }
    if (!detail::tp_dma_rendezvous(sync, 1, ep * (uint64_t) TpSync::kMaxSlices + (uint64_t) p.slices)) return p;
    cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_used_ev), 0);
    for (int s = 0; s < p.slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_rows(p, s, r0, nr);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.peer_sl_sent_ev[s]), 0);
        const uint8_t* mine = sync.sl_send + (size_t) r0 * rb;
        const uint8_t* other = reinterpret_cast<const uint8_t*>(sync.my_recv_sl) + (size_t) r0 * rb;
        if (sync.sl_stage != nullptr) {
            uint8_t* const st = reinterpret_cast<uint8_t*>(sync.sl_stage) + (size_t) r0 * rb;
            cudaMemcpyAsync(st, other, (size_t) nr * rb, cudaMemcpyDefault, ss);
            other = st;
        }
        tp_sum_rows_bf16(sync.rank == 0 ? mine : other, sync.rank == 0 ? other : mine, out16 + (size_t) r0 * row_elems, nr, row_elems, ss);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), ss);
    }
    p.live = true;
    return p;
}

const uint16_t* tp_packed_slice(const TpSliced& p, int s, const TpSync& sync, void* stream) {
    int r0 = 0, nr = 0;
    tp_sliced_rows(p, s, r0, nr);   // aborted: the run fails at its finish, nothing waits on the link
    if (p.live) cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
    return p.out16 + (size_t) r0 * (size_t) p.row_elems;
}

void tp_packed_end(const TpSliced& p, const TpSync& sync, void* stream) {
    if (!p.live) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_used_ev), cs);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sent_ev[p.slices - 1]), 0);
}

// ---- the FP32 all-gather and BF16 / compressed variants (tp_allreduce.hpp)
bool tp_sliced_f32_fits(const TpSync& sync, int rows, int row_elems) {
    return sync.sl_copy != nullptr && sync.dma_bar != nullptr && sync.my_recv_sl != nullptr &&
           sync.peer_recv_sl != nullptr && sync.my_recv_ag_f32 != nullptr && sync.peer_recv_ag_f32 != nullptr &&
           sync.peer_dev >= 0 && rows > 0 && row_elems > 0 && (row_elems & 7) == 0 &&
           (int64_t) rows * row_elems <= sync.sl_elems;
}

void tp_sliced_f32_rows(const TpSlicedF32& p, int s, int& r0, int& nr) {
    r0 = (int) ((int64_t) p.rows * s / p.slices);
    nr = (int) ((int64_t) p.rows * (s + 1) / p.slices) - r0;
}

TpSlicedF32 tp_sliced_begin_f32(const float* in_local, float* out32, int rows, int row_elems, const TpSync& sync,
                                void* stream, const std::function<void(int r0, int nr)>& produce) {
    TpSlicedF32 p{in_local, out32, rows, row_elems, detail::tp_sliced_count_wide(rows), false};
    if (!tp_sliced_f32_fits(sync, rows, row_elems)) {
        basalt::log::error("basalt tp", "tp_sliced_begin_f32: %d rows of %d do not fit the receive area", rows, row_elems);
        std::exit(1);
    }
    p.live = sliced_begin_f32_impl(in_local, out32, sync.my_recv_ag_f32, sync.peer_recv_ag_f32,
                                  rows, row_elems, p.slices, sync, stream, produce);
    return p;
}

const float* tp_sliced_slice_f32(const TpSlicedF32& p, int s, const TpSync& sync, void* stream) {
    int r0 = 0, nr = 0;
    tp_sliced_f32_rows(p, s, r0, nr);
    const size_t off = (size_t) r0 * (size_t) p.row_elems;
    if (!p.live) return p.out32 + off;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_ag_ev[s]), 0);
    return p.out32 + off;
}

void tp_sliced_end_f32(const TpSlicedF32& p, const TpSync& sync, void* stream) {
    if (!p.live) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sent_ev[p.slices - 1]), 0);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_push_ev[p.slices - 1]), 0);
    cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_used_ev), cs);
}

namespace detail {
int tp_sliced_count_wide(int rows) noexcept {
    return std::max(1, std::min({rows / 1024, TpSync::kMaxSlices, rows / 257}));
}

bool tp_dma_rendezvous(const TpSync& sync, int which, uint64_t ep) noexcept {
    auto* bar = static_cast<TpDmaBarrier*>(sync.dma_bar);
    auto field = which == 0 ? &TpDmaBarrier::Rank::sent
               : which == 1 ? &TpDmaBarrier::Rank::posted
                            : &TpDmaBarrier::Rank::summed;
    return rendezvous(*bar, field, sync.rank, ep, sync.h_abort);
}
}  // namespace detail

}  // namespace basalt::kernels
