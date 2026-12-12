// src/models/qwen4exp/kernels/tp_allreduce.cu - 2-GPU All-Reduce and the sync pair over P2P or host memory (see
// tp_allreduce.hpp).
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "tp_sync.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace basalt::kernels {
namespace {

using namespace tp_detail;

// Single-block PUSH FP32 All-Reduce (keeps up to 8 float4 per thread in registers for decode T<=8, N=2048).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_f32_1blk_kernel(const float* __restrict__ in_local, float* __restrict__ out,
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
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u64(peer_sig, ep);
        spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
    }
    __syncthreads();
    pdl_launch_dependents();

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

// Multi-block PUSH FP32 All-Reduce for larger payloads (and PDL-enabled small payloads with register caching).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_f32_multi_kernel(const float* __restrict__ in_local, float* __restrict__ out,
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
    if (tid == 0) {
        __threadfence_system();
        const uint32_t arrived = atomicAdd(arrive_cnt, 1u) + 1u;
        if (arrived == (uint32_t) gridDim.x) {
            *arrive_cnt = 0u;
            *my_epoch = ep;
            st_release_sys_u64(peer_sig, ep);
            spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
            st_release_gpu_u64(local_ready, ep);
        } else {
            spin_wait_gpu_sig(local_ready, ep, abort_flag, timeout_flag);
            // every block acquires the peer's flag at system scope itself before it reads the inbox (a gpu-scope
            // relay through local_ready does not order this block's reads of a host-memory inbox)
            (void) ld_acquire_sys_u64(my_sig);
        }
    }
    __syncthreads();
    pdl_launch_dependents();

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
    // the sliced all-reduce's two rendezvous per epoch: `sent` (each rank recorded its sl_used_ev of the epoch before)
    // and `posted` (each rank recorded this epoch's sl_sent_ev)
    std::atomic<uint64_t> sent[2] = {0, 0};
    std::atomic<uint64_t> posted[2] = {0, 0};
};

// both ranks' host threads at epoch `ep` of `flag`; false when the sync was aborted
bool rendezvous(std::atomic<uint64_t>* flag, int rank, uint64_t ep, const uint32_t* h_abort) {
    flag[rank].store(ep, std::memory_order_release);
    while (flag[1 - rank].load(std::memory_order_acquire) < ep) {
        if (h_abort != nullptr && *reinterpret_cast<const volatile uint32_t*>(h_abort) != 0u) return false;
        std::this_thread::yield();
    }
    return true;
}

// the sliced all-reduce's sum of a slice: rank 0's partial plus rank 1's in FP32 (on both ranks), rounded to BF16 once
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_sliced_add_kernel(const float* __restrict__ in_local, const float* __restrict__ recv, uint16_t* __restrict__ out16,
                     int n_elems, int rank) {
    const int n_vec = n_elems >> 2;
    const float4* in_v = reinterpret_cast<const float4*>(in_local);
    const float4* rv = reinterpret_cast<const float4*>(recv);
    uint2* out_v = reinterpret_cast<uint2*>(out16);
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < n_vec; i += gridDim.x * kThreads) {
        const float4 a = in_v[i];
        const float4 b = ld_cg_v4_f32(rv + i);
        const float4 r0 = rank == 0 ? a : b, r1 = rank == 0 ? b : a;
        const __nv_bfloat162 lo = __floats2bfloat162_rn(r0.x + r1.x, r0.y + r1.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(r0.z + r1.z, r0.w + r1.w);
        out_v[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
}

}  // namespace

bool tp_link_choose(int dev0, int dev1, const std::string& force, TpLink& link, std::string& err) {
    int c01 = 0, c10 = 0;
    if (cudaDeviceCanAccessPeer(&c01, dev0, dev1) != cudaSuccess) c01 = 0;
    if (cudaDeviceCanAccessPeer(&c10, dev1, dev0) != cudaSuccess) c10 = 0;
    (void) cudaGetLastError();
    const bool p2p = c01 && c10;
    if (force == "host") {
        link = TpLink::Host;
    } else if (force == "p2p") {
        if (!p2p) {
            err = "--diag-tensor-link p2p: CUDA reports no peer access both ways between GPU " + std::to_string(dev0) +
                  " and GPU " + std::to_string(dev1) + " (" + std::to_string(c01) + "/" + std::to_string(c10) + ")";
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
bool tp_sync_alloc(TpSync pair[2], int dev0, int dev1, int max_f32_elems, int64_t sliced_elems, TpLink link,
                   std::string& err) {
    pair[0] = TpSync{};
    pair[1] = TpSync{};
    if (dev0 < 0 || dev1 < 0 || dev0 == dev1) {
        err = "tp_sync_alloc: requires two distinct CUDA devices";
        return false;
    }
    const bool host = link == TpLink::Host;
    const bool prompt = sliced_elems > 0;
    const bool head = !prompt && max_f32_elems >= 65536;   // the verifier's pair: rank 0's head top-k inbox
    auto up = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    const size_t f32_bytes = max_f32_elems > 0 ? up((size_t) TpSync::kSlots * (size_t) max_f32_elems * sizeof(float)) : 0;
    const size_t sl_bytes = prompt ? up((size_t) sliced_elems * sizeof(float)) : 0;
    const size_t topk_bytes = head ? up((size_t) TpSync::kSlots * TpSync::kHeadMaxT * TpSync::kHeadSub * TpSync::kHeadMaxK *
                                        sizeof(uint64_t)) : 0;
    // [abort][timeout][sig0][sig1][hsig0][hsig1] 256 B each; with host memory then inbox 0, inbox 1, rank 0's top-k,
    // sliced area 0, 1
    const size_t words = 6 * 256;
    const size_t total = words + (host ? 2 * f32_bytes + topk_bytes + 2 * sl_bytes : 0);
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

    const int devs[2] = {dev0, dev1};
    bool ok = true;
    for (int r = 0; r < 2 && ok; ++r) {
        const basalt::core::OnDevice on(devs[r]);
        if (!host) {
            const cudaError_t pe = cudaDeviceEnablePeerAccess(devs[1 - r], 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                err = std::string("tp_sync_alloc: cudaDeviceEnablePeerAccess failed: ") + cudaGetErrorString(pe);
                ok = false;
                break;
            }
            (void) cudaGetLastError();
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
            if (head && r == 0) s.my_head_topk = static_cast<uint64_t*>(dp(topk_h));
        } else {
            ok = ok && cudaMalloc(&s.my_sig, sizeof(uint64_t)) == cudaSuccess &&
                 cudaMalloc(&s.head_sig, sizeof(uint64_t)) == cudaSuccess &&
                 cudaMemset(s.my_sig, 0, sizeof(uint64_t)) == cudaSuccess &&
                 cudaMemset(s.head_sig, 0, sizeof(uint64_t)) == cudaSuccess;
            if (ok && max_f32_elems > 0)
                ok = cudaMalloc(&s.my_recv_f32, f32_bytes) == cudaSuccess && cudaMemset(s.my_recv_f32, 0, f32_bytes) == cudaSuccess;
            if (ok && prompt) ok = cudaMalloc(&s.my_recv_sl, sl_bytes) == cudaSuccess;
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
        if (ok && prompt) {   // the sliced all-reduce: its copy stream and events
            const auto event = [&](void*& slot_ev) {
                cudaEvent_t ev = nullptr;
                ok = ok && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
                slot_ev = ev;
            };
            cudaStream_t cs = nullptr;
            ok = ok && cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess;
            s.sl_copy = cs;
            event(s.sl_used_ev);
            for (int sl = 0; sl < TpSync::kMaxSlices; ++sl) {
                event(s.sl_in_ev[sl]);
                event(s.sl_sent_ev[sl]);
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
        pair[r].dma_bar = bar;
        for (int sl = 0; sl < TpSync::kMaxSlices; ++sl) pair[r].peer_sl_sent_ev[sl] = pair[1 - r].sl_sent_ev[sl];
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
            if (pair[r].sl_used_ev) cudaEventDestroy(static_cast<cudaEvent_t>(pair[r].sl_used_ev));
            for (int sl = 0; sl < TpSync::kMaxSlices; ++sl)
                for (void* ev : {pair[r].sl_in_ev[sl], pair[r].sl_sent_ev[sl]})
                    if (ev) cudaEventDestroy(static_cast<cudaEvent_t>(ev));
            if (pair[r].link == TpLink::P2P) {   // with host memory these live in the region
                if (pair[r].my_sig) cudaFree(pair[r].my_sig);
                if (pair[r].head_sig) cudaFree(pair[r].head_sig);
                if (pair[r].my_recv_f32) cudaFree(pair[r].my_recv_f32);
                if (pair[r].my_recv_sl) cudaFree(pair[r].my_recv_sl);
                if (pair[r].my_head_topk) cudaFree(pair[r].my_head_topk);
            }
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
    return sync.h_timeout != nullptr && *reinterpret_cast<const volatile uint32_t*>(sync.h_timeout) != 0u;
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

// ---- the sliced prompt all-reduce (tp_allreduce.hpp).  Per epoch, on each rank's host thread:
//   begin: record `in` complete; rendezvous `sent` (the peer recorded sl_used_ev of the epoch before, so its receive
//          area is free once that event completes); the copy stream waits for both, then pushes each slice into the
//          peer's area and records sl_sent_ev[s]; rendezvous `posted` (the peer recorded this epoch's sl_sent_ev)
//   slice: the caller's stream waits for the peer's sl_sent_ev[s] and adds the slice, rounding the sum to BF16
//   end:   record sl_used_ev after the caller's reads; the caller's stream waits for this rank's last send
// An event is re-recorded only past a rendezvous the other rank reaches after enqueueing its wait on it, so every
// wait sees the record of its own epoch.  The sends are plain copies (cudaMemcpyDefault): into the peer's VRAM over
// P2P, or into the host region.
bool tp_sliced_fits(const TpSync& sync, int rows, int row_elems) {
    return sync.sl_copy != nullptr && sync.dma_bar != nullptr && sync.my_recv_sl != nullptr &&
           sync.peer_recv_sl != nullptr && sync.peer_dev >= 0 && rows > 0 && row_elems > 0 && (row_elems & 3) == 0 &&
           (int64_t) rows * row_elems <= sync.sl_elems;
}
int tp_sliced_count(int rows) {
    // slices of more than 256 rows: the hc down product (fp8_a8_gemm_f32, fp8_gemm.cu) takes one schedule for every
    // token count above 256, and the token tiling leaves each output's k reduction alone, so its rows come out as an
    // unsliced call's
    static const int forced = (int) basalt::core::exp_flag("tp_ar_slices", 0.0);
    // (2048-row slices by default, at most 4: 6 and 8 measured slower; tp_ar_slices sets the count, up to kMaxSlices)
    const int n = forced > 0 ? forced : rows / 2048;
    return std::max(1, std::min({n, forced > 0 ? TpSync::kMaxSlices : 4, TpSync::kMaxSlices, rows / 257}));
}

void tp_sliced_rows(const TpSliced& p, int s, int& r0, int& nr) {
    r0 = (int) ((int64_t) p.rows * s / p.slices);
    nr = (int) ((int64_t) p.rows * (s + 1) / p.slices) - r0;
}

TpSliced tp_sliced_begin(const float* in_local, int rows, int row_elems, const TpSync& sync, void* stream,
                         const std::function<void(int r0, int nr)>& produce) {
    TpSliced p;
    p.in = in_local;
    p.rows = rows;
    p.row_elems = row_elems;
    p.slices = tp_sliced_count(rows);
    if (!tp_sliced_fits(sync, rows, row_elems)) {
        basalt::log::error("basalt tp", "tp_sliced_begin: %d rows of %d do not fit the receive area", rows, row_elems);
        std::exit(1);
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStream_t cp = static_cast<cudaStream_t>(sync.sl_copy);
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
    if (!rendezvous(bar->sent, sync.rank, ep, sync.h_abort)) return p;
    cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.peer_sl_used_ev), 0);
    for (int s = 0; s < p.slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_rows(p, s, r0, nr);
        const size_t off = (size_t) r0 * (size_t) row_elems;
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaMemcpyAsync(sync.peer_recv_sl + off, in_local + off, (size_t) nr * (size_t) row_elems * sizeof(float),
                        cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sent_ev[s]), cp);
    }
    if (!rendezvous(bar->posted, sync.rank, ep, sync.h_abort)) return p;
    p.live = true;
    return p;
}

const uint16_t* tp_sliced_slice(const TpSliced& p, int s, uint16_t* out16, const TpSync& sync, void* stream) {
    int r0 = 0, nr = 0;
    tp_sliced_rows(p, s, r0, nr);
    const size_t off = (size_t) r0 * (size_t) p.row_elems;
    if (!p.live) return out16 + off;   // aborted: the run fails at its finish, nothing waits on the link
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.peer_sl_sent_ev[s]), 0);
    const int n = nr * p.row_elems;
    const int blocks = std::min(256, ((n >> 2) + 255) / 256);
    tp_sliced_add_kernel<256><<<blocks, 256, 0, cs>>>(p.in + off, sync.my_recv_sl + off, out16 + off, n, sync.rank);
    return out16 + off;
}

void tp_sliced_end(const TpSliced& p, const TpSync& sync, void* stream) {
    if (!p.live) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_used_ev), cs);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sent_ev[p.slices - 1]), 0);
}

}  // namespace basalt::kernels
