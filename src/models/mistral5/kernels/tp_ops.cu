// src/models/mistral5/kernels/tp_ops.cu - Mistral 5 TP=2 CUDA kernels (basalt/models/mistral5/kernels.hpp, the "2-GPU
// tensor parallelism" section): the vocab-sharded head's row gather, the masked MoE latent partial, and the fused
// exchange kernels that fold a partial into the pair's deterministic FP32 all-reduce (over P2P the decode stream step
// sends its partial as BF16 words that are their own arrival flags, tp_ar_wire.cuh: both ranks still sum the same decoded
// values, rank 0's first).
//
// The other fused kernels follow src/kernels/cuda/tp_allreduce.cu's protocol exactly: posted PUSH writes into the peer's
// 4-slot ring at `slot = ep & 3`, a system-scope release of the epoch into the peer's signal, an acquire spin on our
// own, then `rank 0 + rank 1` in that order on both ranks (IEEE addition commutes, so both ranks hold the same bits).
// Every kernel launched through launch_pdl calls pdl_wait() before its first global load (tools/check_pdl_order.py).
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
static void tpseg_ensure();
SyncArgs sync_args(const TpSync& s) {
    SyncArgs sa{s.my_recv_f32, s.peer_recv_f32, s.max_f32_elems, s.rank, s.my_epoch, s.my_sig, s.peer_sig,
                s.arrive_cnt, s.local_ready, s.d_abort, s.d_timeout, s.my_words, s.peer_words};
    static const bool tpseg_on = std::getenv("BASALT_TP_TIMING") != nullptr;
    if (tpseg_on) { sa.tpseg = g_tpseg_mapped; sa.tpseg_n = g_tpseg_n_mapped; }
    return sa;
}

// ---- gather_rows_tp2 ------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kRowThreads)
gather_rows_tp2_kernel(const uint8_t* __restrict__ h0, const uint8_t* __restrict__ h1, int64_t r0, int64_t row_bytes,
                       const int32_t* __restrict__ ids, uint8_t* __restrict__ dst, bool vec, bool striped) {
    const int64_t i = blockIdx.x;
    const int32_t id = ids[i];
    if (id < 0) return;
    // striped: bk::tp_head_stripe_rank / tp_head_stripe_local
    const bool hi = striped ? ((id >> 7) & 1) != 0 : id >= r0;
    const int64_t local = striped ? (int64_t) (((id >> 8) << 7) | (id & 127)) : hi ? (int64_t) id - r0 : (int64_t) id;
    const uint8_t* src = (hi ? h1 : h0) + local * row_bytes;
    uint8_t* out = dst + i * row_bytes;
    int64_t done = 0;
    if (vec) {
        const int64_t nv = row_bytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(out);
        for (int64_t v = threadIdx.x; v < nv; v += blockDim.x) d4[v] = s4[v];
        done = nv << 4;
    }
    for (int64_t b = done + threadIdx.x; b < row_bytes; b += blockDim.x) out[b] = src[b];
}

// ---- latent_masked_sum ----------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kRowThreads)
latent_masked_sum_kernel(const float* e, const float* w, const int32_t* ids, const uint8_t* own_mask, int k, int width,
                         float* out) {
    bk::pdl_wait();
    const int64_t r = blockIdx.x;
    Slots s;
    load_slots(s, w, ids, own_mask, nullptr, r, k);
    float* o = out + (size_t) r * (size_t) width;
    for (int c = threadIdx.x; c < width; c += kRowThreads) {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kSlotsMax; ++j)
            if (j < k && s.on[j]) v += s.w[j] * e[(size_t) (r * k + j) * (size_t) width + c];
        o[c] = v;
    }
}

// ---- tp_latent_combine_allreduce_norm -------------------------------------------------------------------------------

// A block per row (width <= 4096, so a thread holds at most 4 float4 of it).
// Wait on host doorbell while also exiting early on a TP pair abort.
// BASALT_TP_TIMING (§7.2-lite for TP): block-0 clock64 segment sums (cycles), buckets by rows<=4 / 5..31 / >=32.
// Segments: 0 entry->bell done, 1 merge read, 2 exchange wait, 3 pairsum+norm.
static void tpseg_ensure() {
    if (g_tpseg_mapped) return;
    if (cudaHostAlloc((void**) &g_tpseg_mapped, 3 * 4 * sizeof(unsigned long long), cudaHostAllocMapped) != cudaSuccess) return;
    if (cudaHostAlloc((void**) &g_tpseg_n_mapped, 3 * sizeof(unsigned long long), cudaHostAllocMapped) != cudaSuccess) return;
    memset(g_tpseg_mapped, 0, 3 * 4 * sizeof(unsigned long long));
    memset(g_tpseg_n_mapped, 0, 3 * sizeof(unsigned long long));
}
struct TpSegPrinter {
    TpSegPrinter() { if (std::getenv("BASALT_TP_TIMING")) tpseg_ensure(); }
    ~TpSegPrinter() { print(); }
    static void print() {
        if (!g_tpseg_mapped) return;
        int khz = 0, cur = 0;
        cudaGetDevice(&cur);
        cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, cur);
        const double ghz = khz / 1e6;
        for (int b = 0; b < 3; ++b) {
            const uint64_t n = g_tpseg_n_mapped[b];
            if (!n) continue;
            double us[4];
            uint64_t cyc[4];
            for (int i = 0; i < 4; ++i) {
                cyc[i] = g_tpseg_mapped[b * 4 + i] / n;
                us[i] = g_tpseg_mapped[b * 4 + i] / (double) n / (ghz * 1e3);
            }
            fprintf(stderr,
                    "basalt mistral5: TPSEG bucket%d: %llu launches, bell %.2f us, merge %.2f, exchange %.2f, sum+norm %.2f (cycles/launch bell=%llu merge=%llu exch=%llu sum=%llu)\n",
                    b, (unsigned long long) n, us[0], us[1], us[2], us[3],
                    (unsigned long long) cyc[0], (unsigned long long) cyc[1],
                    (unsigned long long) cyc[2], (unsigned long long) cyc[3]);
        }
    }
    static bool g_tp_timing_on_host;
};
bool TpSegPrinter::g_tp_timing_on_host = false;
static TpSegPrinter g_tpseg_printer;

__device__ __forceinline__ bool doorbell_spin_tp(const uint32_t* flag, uint32_t want, const uint32_t* bell_abort,
                                                 const uint32_t* tp_abort, uint32_t* timeout_flag, int abort_every) {
    int until_abort = abort_every;
    for (;;) {
        if (--until_abort == 0) {
            if (bell_abort && bk::doorbell_load_relaxed(bell_abort)) {
                if (tp_abort && timeout_flag) give_up(tp_abort, timeout_flag);
                return false;
            }
            if (tp_abort && bk::doorbell_load_relaxed(tp_abort)) return false;
            until_abort = abort_every;
        }
        if (bk::doorbell_load_relaxed(flag) == want) {
            cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
            return true;
        }
        spin_pause();
    }
}

template <bool kMulti, bool kP2P, bool kMerge>
__global__ void __launch_bounds__(kRowThreads)
tp_latent_ar_norm_kernel(const float* e, const float* w, const int32_t* ids, const uint8_t* own_mask, int k, int width,
                         const float* norm, float eps, float* out, const unsigned long long* ring_tab,
                         const float* host_rows, MoeBell* bell, const uint32_t* seq, SyncArgs sa) {
    const uint64_t tp_t0 = sa.tpseg != nullptr ? clock64() : 0;
    bk::pdl_wait();
    __shared__ uint64_t s_ep;
    __shared__ uint32_t s_host_ok;
    __shared__ uint64_t s_tp1, s_tp2, s_tp3;
    const int tid = threadIdx.x;
    const int64_t r = blockIdx.x;
    if (tid == 0) {
        s_tp1 = tp_t0;  // non-CPU rows: no doorbell wait, bell segment = 0
        s_ep = next_epoch<kMulti>(sa.my_epoch);
        s_host_ok = 1u;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    const int nv = width >> 2;
    float4* peer_v = reinterpret_cast<float4*>(sa.peer_recv + (size_t) slot * sa.stride + (size_t) r * width);
    const float4* my_v = reinterpret_cast<const float4*>(sa.my_recv + (size_t) slot * sa.stride + (size_t) r * width);

    Slots s;
    const bool row_cpu = load_slots<kMerge>(s, w, ids, own_mask, ring_tab, r, k);
    if constexpr (kMerge) {
        if (row_cpu) {
            if (tid == 0) s_host_ok = doorbell_spin_tp(&bell->done, *seq, &bell->abort, sa.abort_flag, sa.timeout_flag, 8);
            __syncthreads();
            if (tid == 0) s_tp1 = clock64();
        }
    }
    const bool host_ok = kMerge ? (s_host_ok != 0u) : false;
    float4 reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = tid + i * kRowThreads;
        if (v < nv) {
            reg[i] = masked_vec<kMerge>(s, e, host_rows, host_ok, r, k, width, v);
            st_wt_v4_f32(peer_v + v, reg[i]);
        }
    }
    __syncthreads();
    if (tid == 0) s_tp2 = clock64();
    bk::pdl_launch_dependents();
    const bool failed = tid == 0 &&
        !exchange<kMulti, kP2P>(ep, sa.my_epoch, sa.my_sig, sa.peer_sig, sa.arrive_cnt, sa.local_ready, sa.abort_flag,
                               sa.timeout_flag);
    if (__syncthreads_or(failed)) return;
    if (tid == 0) s_tp3 = clock64();

    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = tid + i * kRowThreads;
        if (v < nv) {
            reg[i] = pair_sum(sa.rank, reg[i], ld_cg_v4_f32(my_v + v));
            ss += sq4(reg[i]);
        }
    }
    const float inv = 1.0f / sqrtf(block_sum<kRowThreads>(ss) / (float) width + eps);
    float4* o = reinterpret_cast<float4*>(out + (size_t) r * width);
    const float4* nm = reinterpret_cast<const float4*>(norm);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = tid + i * kRowThreads;
        if (v < nv) {
            const float4 g = nm[v];
            o[v] = make_float4(reg[i].x * inv * g.x, reg[i].y * inv * g.y, reg[i].z * inv * g.z, reg[i].w * inv * g.w);
        }
    }
    if (sa.tpseg != nullptr && blockIdx.x == 0 && tid == 0) {
        const uint64_t t4 = clock64();
        const int b = gridDim.x <= 4 ? 0 : gridDim.x < 32 ? 1 : 2;
        atomicAdd(&sa.tpseg[b * 4 + 0], s_tp1 - tp_t0);
        atomicAdd(&sa.tpseg[b * 4 + 1], s_tp2 - s_tp1);
        atomicAdd(&sa.tpseg[b * 4 + 2], s_tp3 - s_tp2);
        atomicAdd(&sa.tpseg[b * 4 + 3], t4 - s_tp3);
        atomicAdd(&sa.tpseg_n[b], 1ULL);
    }
}

// One warp: lane l carries val[4 l .. 4 l + 3] (n <= 128).
__global__ void __launch_bounds__(32) tp_broadcast_i32_kernel(int32_t* val, int n, SyncArgs sa) {
    bk::pdl_wait();
    __shared__ uint64_t s_ep;
    const int lane = threadIdx.x;
    if (lane == 0) s_ep = next_epoch<false>(sa.my_epoch);
    __syncwarp();
    const uint64_t ep = s_ep;
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    float4* peer_v = reinterpret_cast<float4*>(sa.peer_recv + (size_t) slot * sa.stride);
    const float4* my_v = reinterpret_cast<const float4*>(sa.my_recv + (size_t) slot * sa.stride);
    auto at = [&](int j) { return 4 * lane + j < n ? __int_as_float(val[4 * lane + j]) : 0.f; };
    if (sa.rank == 0 && 4 * lane < n) st_wt_v4_f32(peer_v + lane, make_float4(at(0), at(1), at(2), at(3)));
    __syncwarp();
    bool ok = true;
    if (lane == 0) {
        __threadfence_system();
        st_release_sys_u64(sa.peer_sig, ep);
        ok = spin_wait_sig(sa.my_sig, ep, sa.abort_flag, sa.timeout_flag);
    }
    if (!__all_sync(0xffffffffu, ok)) return;
    __syncwarp();
    if (sa.rank == 1 && 4 * lane < n) {
        const float4 r = ld_cg_v4_f32(my_v + lane);
        const float f[4] = {r.x, r.y, r.z, r.w};
        for (int j = 0; j < 4 && 4 * lane + j < n; ++j) val[4 * lane + j] = __float_as_int(f[j]);
    }
}

// The verify window's accepted row as a greedy check sees it (the first row whose pick is not the next row's token, else
// the last) into *a_out, and that row of `h` [rows][width] into `out`: the drafter's input after the window.
__global__ void __launch_bounds__(256) tp_accept_row_kernel(const int32_t* pick, const int32_t* tok, int rows,
                                                            const float* h, int width, float* out, int32_t* a_out) {
    bk::pdl_wait();
    int a = 0;
    while (a < rows - 1 && pick[a] == tok[a + 1]) ++a;
    if (threadIdx.x == 0) *a_out = a;
    const float4* src = reinterpret_cast<const float4*>(h + (size_t) a * width);
    for (int v = threadIdx.x; v < (width >> 2); v += blockDim.x) reinterpret_cast<float4*>(out)[v] = src[v];
}

// The draft pick of a vocab-sharded head from both ranks' 16-byte MxScreenPartial {id, best_ex, lse_m, lse_sum}, rank 0's
// first on both ranks: the higher exact score (rank 0's on a tie: its rows come first, and mx_screen_top1 takes the lowest
// row), the probability over both shards' log-sum-exp.  Both ranks write the same bits.
__global__ void __launch_bounds__(32)
tp_draft_screen_reduce_kernel(const float4* local, int32_t* out_id, float* out_prob, SyncArgs sa) {
    bk::pdl_wait();
    if (threadIdx.x != 0) return;
    const float4 mine = ld_cg_v4_f32(local);
    const uint64_t ep = next_epoch<false>(sa.my_epoch);
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    st_wt_v4_f32(reinterpret_cast<float4*>(sa.peer_recv + (size_t) slot * sa.stride), mine);
    __threadfence_system();
    st_release_sys_u64(sa.peer_sig, ep);
    if (!spin_wait_sig(sa.my_sig, ep, sa.abort_flag, sa.timeout_flag)) return;
    const float4 peer = ld_cg_v4_f32(reinterpret_cast<const float4*>(sa.my_recv + (size_t) slot * sa.stride));
    const float4 p0 = sa.rank == 0 ? mine : peer, p1 = sa.rank == 0 ? peer : mine;
    const bool take1 = p1.y > p0.y;
    const int32_t id = __float_as_int(take1 ? p1.x : p0.x);
    const float best = take1 ? p1.y : p0.y;
    if (!isfinite(best)) {   // both shards empty
        *out_id = 0;
        if (out_prob) *out_prob = 1.0f;
        return;
    }
    const float m = fmaxf(p0.z, p1.z);
    const float s = (p0.w > 0.f ? p0.w * expf(p0.z - m) : 0.f) + (p1.w > 0.f ? p1.w * expf(p1.z - m) : 0.f);
    *out_id = id;
    if (out_prob) *out_prob = s > 0.f ? expf(best - m) / s : 1.0f;
}

// ---- tp_add_allreduce_f32 -------------------------------------------------------------------------------------------

// out = (a + b) of rank 0 + (a + b) of rank 1. `out` may alias `a` or `b`: a thread reads its elements before it writes
// them and no other thread touches them, so nothing here is __restrict__.
template <int kThreads, int kRegs, bool kMulti, bool kP2P>
__global__ void __launch_bounds__(kThreads)
tp_add_ar_kernel(const float* a, const float* b, float* out, int n_elems, SyncArgs sa) {
    bk::pdl_wait();
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * kThreads + tid;
    const int gstride = gridDim.x * kThreads;
    if (tid == 0) s_ep = next_epoch<kMulti>(sa.my_epoch);
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    const int nv = n_elems >> 2;
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4* peer_v = reinterpret_cast<float4*>(sa.peer_recv + (size_t) slot * sa.stride);
    const float4* my_v = reinterpret_cast<const float4*>(sa.my_recv + (size_t) slot * sa.stride);
    float4* out4 = reinterpret_cast<float4*>(out);

    float4 reg[kRegs];
#pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        const int i = gtid + r * gstride;
        if (i < nv) { reg[r] = add4(a4[i], b4[i]); st_wt_v4_f32(peer_v + i, reg[r]); }
    }
    for (int i = gtid + kRegs * gstride; i < nv; i += gstride) st_wt_v4_f32(peer_v + i, add4(a4[i], b4[i]));
    __syncthreads();
    bk::pdl_launch_dependents();
    const bool failed = tid == 0 &&
        !exchange<kMulti, kP2P>(ep, sa.my_epoch, sa.my_sig, sa.peer_sig, sa.arrive_cnt, sa.local_ready, sa.abort_flag,
                               sa.timeout_flag);
    if (__syncthreads_or(failed)) return;
#pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        const int i = gtid + r * gstride;
        if (i < nv) out4[i] = pair_sum(sa.rank, reg[r], ld_cg_v4_f32(my_v + i));
    }
    for (int i = gtid + kRegs * gstride; i < nv; i += gstride)
        out4[i] = pair_sum(sa.rank, add4(a4[i], b4[i]), ld_cg_v4_f32(my_v + i));
}

// ---- tp_mtp_sdsa_moe_ar ---------------------------------------------------------------------------------------------

// A block per row: the payload [sdsa partial (width_e) | masked latent partial (width_l)] of each row in one exchange;
// then res_out = x_in + sdsa sum and lat_out = rms_norm(latent sum) * lat_norm, a row's bits the same at any row count.
// width_l == 0: the sdsa part alone (the fallback's pieces). res_out may alias x_in or sdsa_partial (each element is
// read before its own thread writes it).
template <bool kMulti, bool kP2P>
__global__ void __launch_bounds__(kOneThreads)
tp_mtp_ar_kernel(const float* x_in, const float* sdsa_partial, float* res_out, const float* ex_rows, const float* rw,
                 const int32_t* ids, const uint8_t* own_mask, int k, int width_e, int width_l, const float* lat_norm,
                 float eps, float* lat_out, SyncArgs sa) {
    constexpr int kRegs = 2;
    bk::pdl_wait();
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    const int64_t r = blockIdx.x;
    if (tid == 0) s_ep = next_epoch<kMulti>(sa.my_epoch);
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    const int ne = width_e >> 2, nl = width_l >> 2, nv = ne + nl;
    float4* peer_v = reinterpret_cast<float4*>(sa.peer_recv + (size_t) slot * sa.stride) + r * nv;
    const float4* sp4 = reinterpret_cast<const float4*>(sdsa_partial) + r * ne;
    float4 reg[kRegs];
    {
        Slots s;
        if (nl > 0) load_slots(s, rw, ids, own_mask, nullptr, r, k);
        auto partial = [&](int v) { return v < ne ? sp4[v] : masked_vec(s, ex_rows, nullptr, false, r, k, width_l, v - ne); };
#pragma unroll
        for (int i = 0; i < kRegs; ++i)
            if (const int v = tid + i * kOneThreads; v < nv) { reg[i] = partial(v); st_wt_v4_f32(peer_v + v, reg[i]); }
        for (int v = tid + kRegs * kOneThreads; v < nv; v += kOneThreads) st_wt_v4_f32(peer_v + v, partial(v));
    }
    __syncthreads();
    bk::pdl_launch_dependents();
    const bool failed = tid == 0 &&
        !exchange<kMulti, kP2P>(ep, sa.my_epoch, sa.my_sig, sa.peer_sig, sa.arrive_cnt, sa.local_ready, sa.abort_flag,
                               sa.timeout_flag);
    if (__syncthreads_or(failed)) return;
    const float4* my_v = reinterpret_cast<const float4*>(sa.my_recv + (size_t) slot * sa.stride) + r * nv;
    const float4* x4 = reinterpret_cast<const float4*>(x_in + r * width_e);
    float4* res4 = reinterpret_cast<float4*>(res_out + r * width_e);
    float4* lat4 = reinterpret_cast<float4*>(nl > 0 ? lat_out + r * width_l : lat_out);
    float ss = 0.f;
    auto finish = [&](int v, float4 p) {
        const float4 t = pair_sum(sa.rank, p, ld_cg_v4_f32(my_v + v));
        if (v < ne) res4[v] = add4(x4[v], t);
        else { lat4[v - ne] = t; ss += sq4(t); }
    };
#pragma unroll
    for (int i = 0; i < kRegs; ++i)
        if (const int v = tid + i * kOneThreads; v < nv) finish(v, reg[i]);
    if (tid + kRegs * kOneThreads < nv) {
        Slots s;
        if (nl > 0) load_slots(s, rw, ids, own_mask, nullptr, r, k);
        for (int v = tid + kRegs * kOneThreads; v < nv; v += kOneThreads)
            finish(v, v < ne ? sp4[v] : masked_vec(s, ex_rows, nullptr, false, r, k, width_l, v - ne));
    }
    if (nl == 0) return;   // uniform across the block
    const float inv = 1.0f / sqrtf(block_sum<kOneThreads>(ss) / (float) width_l + eps);
    const float4* nm = reinterpret_cast<const float4*>(lat_norm);
    for (int v = tid; v < nv; v += kOneThreads) {
        if (v < ne) continue;
        const float4 t = lat4[v - ne], g = nm[v - ne];
        lat4[v - ne] = make_float4(t.x * inv * g.x, t.y * inv * g.y, t.z * inv * g.z, t.w * inv * g.w);
    }
}

// ---- tp_ar_stream_step (its kernel and wire formats: tp_ar_wire.cuh) ------------------------------------------------

}  // namespace
}  // namespace basalt::models::mistral5

#include "tp_ar_wire.cuh"

namespace basalt::models::mistral5 {
namespace {

// ---- gdp_scan_layers (batched 32-layer state settle scan) -----------------------------------------------------------

constexpr int kLayerScanWarps = 8;
template <int N>
__global__ void __launch_bounds__(kLayerScanWarps * 32)
gdp_scan_layers_kernel(const float* __restrict__ rec_conv, int64_t conv_lstride, const float* __restrict__ rec_ab,
                       int64_t ab_lstride, int64_t ld_ab, float* __restrict__ state, int64_t state_lstride, int rows,
                       int heads) {
    bk::pdl_wait();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * kLayerScanWarps + (threadIdx.x >> 5);
    if (gw >= heads * kGdpV) return;
    const int l = blockIdx.y;
    const int h = gw / kGdpV, v = gw % kGdpV;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
    const int cols = qc + kc + heads * N * kGdpV;
    const float* conv = rec_conv + (size_t) l * (size_t) conv_lstride;
    const float* ab = rec_ab + (size_t) l * (size_t) ab_lstride;
    float* srow = state + (size_t) l * (size_t) state_lstride + ((size_t) h * kGdpV + v) * kGdpK;
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = srow[lane + 32 * i];
    for (int r = 0; r < rows; ++r) {
        const float* cr = conv + (size_t) r * cols;
        const float* abr = ab + (size_t) r * ld_ab;
        const float decay = abr[h];
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= decay;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float kvec[4], sk = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                kvec[i] = cr[qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i];
                sk += s[i] * kvec[i];
            }
            sk = warp_sum(sk);
            const float vv = cr[qc + kc + ((size_t) h * N + j) * kGdpV + v];
            const float d = abr[heads + h * N + j] * (vv - sk);
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += d * kvec[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) srow[lane + 32 * i] = s[i];
}

// ---- conversions ----------------------------------------------------------------------------------------------------

__global__ void f32_to_bf16_strided_kernel(const float* x, int64_t ldx, uint16_t* y, int rows, int64_t cols) {
    bk::pdl_wait();
    for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const float* xr = x + r * ldx;
        uint16_t* yr = y + r * cols;
        for (int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; c < cols; c += (int64_t) gridDim.x * blockDim.x)
            yr[c] = __bfloat16_as_ushort(__float2bfloat16_rn(xr[c]));
    }
}

__global__ void bf16_to_f32_bulk_kernel(const uint16_t* x, float* y, int64_t n) {
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __uint_as_float((uint32_t) x[i] << 16);
}

// RMSNorm over [lo | hi] BF16 halves (width cols total) writing ONLY rank's half [width/2] directly as BF16.
__global__ void __launch_bounds__(kRowThreads)
rms_norm_bf16_halves_kshard_kernel(const uint16_t* __restrict__ lo, const uint16_t* __restrict__ hi,
                                   const float* __restrict__ norm, int width, int rank, float eps,
                                   uint16_t* __restrict__ out_bf16) {
    bk::pdl_wait();
    const int tid = threadIdx.x;
    const int64_t r = blockIdx.x;
    const int half = width >> 1, nv = width >> 2, nvh = half >> 2;
    const uint2* lo2 = reinterpret_cast<const uint2*>(lo + (size_t) r * half);
    const uint2* hi2 = reinterpret_cast<const uint2*>(hi + (size_t) r * half);
    const float4* nm4 = reinterpret_cast<const float4*>(norm);
    uint2* dst2 = reinterpret_cast<uint2*>(out_bf16 + (size_t) r * half);
    auto unpack = [](uint2 p) -> float4 {
        return make_float4(__uint_as_float((p.x & 0xffffu) << 16), __uint_as_float(p.x & 0xffff0000u),
                           __uint_as_float((p.y & 0xffffu) << 16), __uint_as_float(p.y & 0xffff0000u));
    };
    auto pack = [](float4 v) -> uint2 {
        const uint32_t a = __bfloat16_as_ushort(__float2bfloat16_rn(v.x));
        const uint32_t b = __bfloat16_as_ushort(__float2bfloat16_rn(v.y));
        const uint32_t c = __bfloat16_as_ushort(__float2bfloat16_rn(v.z));
        const uint32_t d = __bfloat16_as_ushort(__float2bfloat16_rn(v.w));
        return make_uint2(a | (b << 16), c | (d << 16));
    };
    float ss = 0.f;
    float4 saved = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int v = tid; v < nv; v += kRowThreads) {
        const float4 x = unpack(v < nvh ? lo2[v] : hi2[v - nvh]);
        if (v == tid) saved = x;
        ss += sq4(x);
    }
    const float inv = rsqrtf(block_sum<kRowThreads>(ss) / (float) width + eps);
    const int my0 = rank * nvh, my1 = my0 + nvh;
    for (int v = tid; v < nv; v += kRowThreads) {
        if (v < my0 || v >= my1) continue;
        const float4 x = v == tid ? saved : unpack(v < nvh ? lo2[v] : hi2[v - nvh]);
        const float4 g = nm4[v];
        dst2[v - my0] = pack(make_float4(x.x * inv * g.x, x.y * inv * g.y, x.z * inv * g.z, x.w * inv * g.w));
    }
}

unsigned elems_grid(int64_t n, int threads) {
    return (unsigned) std::max<int64_t>(1, std::min<int64_t>((n + threads - 1) / threads, 4096));
}

void need_sync(const TpSync& sync, const char* what) {
    if (!sync.valid() || sync.my_recv_f32 == nullptr || sync.peer_recv_f32 == nullptr || sync.max_f32_elems < 4)
        throw std::runtime_error(std::string("mistral5 ") + what + ": the pair has no FP32 inbox");
}

void tp_mtp_sdsa_piece(const float* x_in, const float* sdsa_partial, float* res_out, int n, const TpSync& sync,
                       cudaStream_t cs) {
    bk::launch_pdl(tp_mtp_ar_kernel<false, true>, dim3(1), dim3(kOneThreads), 0, cs, x_in, sdsa_partial, res_out,
                   (const float*) nullptr, (const float*) nullptr, (const int32_t*) nullptr, (const uint8_t*) nullptr, 0,
                   n, 0, (const float*) nullptr, 0.f, (float*) nullptr, sync_args(sync));
    check("tp_mtp_sdsa_moe_ar");
}

}  // namespace

__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int64_t n) {
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = a[i] + b[i];
}

__global__ void split_peer_ids_kernel(const int32_t* __restrict__ ids, const uint8_t* __restrict__ on_peer,
                                      int32_t* __restrict__ ids_main, int32_t* __restrict__ ids_peer, int n) {
    const int i = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int32_t e = ids[i];
    const bool p = e >= 0 && on_peer[e] != 0;
    ids_main[i] = p ? -1 : e;
    ids_peer[i] = p ? e : -1;
}

__global__ void __launch_bounds__(kRowThreads) latent_peer_sum_kernel(
    const float* __restrict__ e, const float* __restrict__ w, const int32_t* __restrict__ ids_peer,
    int k, int width, float* __restrict__ out) {
    const int r = blockIdx.x;
    float* o = out + (size_t) r * width;
    float wj[kSlotsMax];
    int32_t idj[kSlotsMax];
#pragma unroll
    for (int j = 0; j < kSlotsMax; ++j) {
        const bool ok = j < k;
        idj[j] = ok ? ids_peer[(size_t) r * k + j] : -1;
        wj[j] = (ok && idj[j] >= 0) ? w[(size_t) r * k + j] : 0.f;
    }
    for (int i = threadIdx.x; i < width; i += kRowThreads) {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kSlotsMax; ++j)
            if (j < k && idj[j] >= 0) v += wj[j] * e[((size_t) r * k + j) * width + i];
        o[i] = v;
    }
}

void gather_rows_tp2(const uint8_t* h0, const uint8_t* h1, int64_t r0, int64_t row_bytes, const int32_t* ids,
                     int64_t n_rows, uint8_t* dst, void* stream, bool striped_128) {
    if (n_rows <= 0 || row_bytes <= 0) return;
    const bool vec = aligned16(h0) && aligned16(h1) && aligned16(dst) && (row_bytes & 15) == 0;
    gather_rows_tp2_kernel<<<(unsigned) n_rows, kRowThreads, 0, (cudaStream_t) stream>>>(h0, h1, r0, row_bytes, ids,
                                                                                         dst, vec, striped_128);
    check("gather_rows_tp2");
}

void latent_masked_sum(const float* e, const float* w, const int32_t* ids, const uint8_t* own_mask, int rows, int k,
                       int width, float* out, void* stream) {
    if (rows <= 0 || width <= 0) return;
    if (k < 0 || k > kSlotsMax) throw std::runtime_error("mistral5 latent_masked_sum: more than 16 slots a row");
    bk::launch_pdl(latent_masked_sum_kernel, dim3(rows), dim3(kRowThreads), 0, (cudaStream_t) stream, e, w, ids, own_mask,
                   k, width, out);
    check("latent_masked_sum");
}

void tp_latent_merge_allreduce_norm(const float* e, const float* w, const int32_t* ids, const uint8_t* own_mask,
                                    int rows, int k, int width, const float* norm, float eps, float* out,
                                    const unsigned long long* ring_tab, const float* host_rows, MoeBell* bell,
                                    const uint32_t* seq, const basalt::kernels::TpSync& sync, void* stream) {
    if (rows <= 0 || width <= 0) return;
    if (k < 0 || k > kSlotsMax) throw std::runtime_error("mistral5 tp_latent_merge_allreduce_norm: more than 16 slots a row");
    need_sync(sync, "tp_latent_merge_allreduce_norm");
    cudaStream_t cs = (cudaStream_t) stream;
    if (!norm || !aligned16(e) || !aligned16(out) || !aligned16(norm) || (bell != nullptr && !aligned16(host_rows)))
        throw std::runtime_error("mistral5 tp_latent_merge_allreduce_norm: non-null norm and 16-byte alignment required");
    {
        static const bool tp_timing_env = std::getenv("BASALT_TP_TIMING") != nullptr;
        if (tp_timing_env) {
            static bool tp_timing_set = false;
            if (!tp_timing_set) {
                TpSegPrinter::g_tp_timing_on_host = true;
                tp_timing_set = true;
            }
            static unsigned long long tp_launches = 0;
            if ((++tp_launches % 5000) == 0) TpSegPrinter::print();
        }
    }
    const bool fast = k >= 1 && (width & 3) == 0 && width <= 4096 && rows <= kBatchCap &&
                      (int64_t) rows * width <= sync.max_f32_elems;
    if (!fast) {
        static bool tp_slow_reported = false;
        if (!tp_slow_reported) { tp_slow_reported = true; fprintf(stderr, "basalt mistral5: TPSEG slow-path first hit rows=%d width=%d k=%d cap=%d maxelems=%lld\n", rows, width, k, (int) kBatchCap, (long long) sync.max_f32_elems); }
        if (bell != nullptr) moe_merge(ids, rows, k, ring_tab, host_rows, const_cast<float*>(e), width, bell, seq, stream);
        latent_masked_sum(e, w, ids, own_mask, rows, k, width, out, stream);
        bk::tp_allreduce_f32(out, out, rows * width, sync, stream);
        bk::rms_norm_rows(out, norm, rows, width, eps, out, stream);
        check("tp_latent_merge_allreduce_norm");
        return;
    }
    const SyncArgs sa = sync_args(sync);
    const bool merge = bell != nullptr && ring_tab != nullptr && host_rows != nullptr && seq != nullptr;
    auto launch = [&](auto fn, const unsigned long long* rt, const float* hr, MoeBell* bl, const uint32_t* sq) {
        bk::launch_pdl(fn, dim3(rows), dim3(kRowThreads), 0, cs, e, w, ids, own_mask, k, width, norm, eps, out, rt, hr,
                       bl, sq, sa);
    };
    if (merge) {
        if (rows == 1) launch(tp_latent_ar_norm_kernel<false, true, true>, ring_tab, host_rows, bell, seq);
        else if (sync.link == TpLink::P2P) launch(tp_latent_ar_norm_kernel<true, true, true>, ring_tab, host_rows, bell, seq);
        else launch(tp_latent_ar_norm_kernel<true, false, true>, ring_tab, host_rows, bell, seq);
    } else {
        if (rows == 1) launch(tp_latent_ar_norm_kernel<false, true, false>, nullptr, nullptr, nullptr, nullptr);
        else if (sync.link == TpLink::P2P) launch(tp_latent_ar_norm_kernel<true, true, false>, nullptr, nullptr, nullptr, nullptr);
        else launch(tp_latent_ar_norm_kernel<true, false, false>, nullptr, nullptr, nullptr, nullptr);
    }
    check("tp_latent_merge_allreduce_norm");
}

void tp_broadcast_i32(int32_t* val, const basalt::kernels::TpSync& sync, void* stream, int n) {
    need_sync(sync, "tp_broadcast_i32");
    if (n < 1 || n > 128 || n > sync.max_f32_elems) throw std::runtime_error("mistral5 tp_broadcast_i32: 1 to 128 values");
    bk::launch_pdl(tp_broadcast_i32_kernel, dim3(1), dim3(32), 0, (cudaStream_t) stream, val, n, sync_args(sync));
    check("tp_broadcast_i32");
}

void tp_accept_row(const int32_t* pick, const int32_t* tok, int rows, const float* h, int width, float* out,
                   int32_t* a_out, void* stream) {
    if (rows < 1 || (width & 3) != 0 || !aligned16(h) || !aligned16(out))
        throw std::runtime_error("mistral5 tp_accept_row: rows >= 1, width % 4 and 16-byte rows required");
    bk::launch_pdl(tp_accept_row_kernel, dim3(1), dim3(256), 0, (cudaStream_t) stream, pick, tok, rows, h, width, out, a_out);
    check("tp_accept_row");
}

void tp_draft_screen_reduce(const void* local_partial, int32_t* out_id, float* out_prob,
                            const basalt::kernels::TpSync& sync, void* stream) {
    need_sync(sync, "tp_draft_screen_reduce");
    if (!aligned16(local_partial)) throw std::runtime_error("mistral5 tp_draft_screen_reduce: 16-byte partial required");
    bk::launch_pdl(tp_draft_screen_reduce_kernel, dim3(1), dim3(32), 0, (cudaStream_t) stream,
                   (const float4*) local_partial, out_id, out_prob, sync_args(sync));
    check("tp_draft_screen_reduce");
}

namespace {
// The decode stream step's launch: a block a row; BF16 words over P2P, FP32 wire over host memory.
void launch_ar_step(const TpStepArgs& a, const SyncArgs& sa, int rows, bool p2p, cudaStream_t cs) {
    const dim3 g((unsigned) rows), b((unsigned) (a.width >> 2));
    auto go = [&](auto words) {
        constexpr bool w = decltype(words)::value;
        const bool multi = rows > 1, u2 = a.update2 != nullptr;
        if (!multi && !u2) bk::launch_pdl(tp_ar_stream_step_kernel<w, false, false>, g, b, 0, cs, a, sa);
        else if (!multi) bk::launch_pdl(tp_ar_stream_step_kernel<w, false, true>, g, b, 0, cs, a, sa);
        else if (!u2) bk::launch_pdl(tp_ar_stream_step_kernel<w, true, false>, g, b, 0, cs, a, sa);
        else bk::launch_pdl(tp_ar_stream_step_kernel<w, true, true>, g, b, 0, cs, a, sa);
    };
    if (p2p) go(std::true_type{});
    else go(std::false_type{});
}
}  // namespace

void tp_ar_stream_step(float* streams, const float* update, const float* update2, const float* write,
                       const float* retain, float max_forget, const StreamRead* reads, int n_reads, float eps, int rows,
                       int width, const basalt::kernels::TpSync& sync, void* stream) {
    if (rows <= 0 || width <= 0) return;
    if (n_reads < 0 || n_reads > 2 || !write || !retain || !update)
        throw std::runtime_error("mistral5 tp_ar_stream_step: bad arguments");
    need_sync(sync, "tp_ar_stream_step");
    cudaStream_t cs = (cudaStream_t) stream;
    bool al = aligned16(streams) && aligned16(update) && (!update2 || aligned16(update2));
    bool bf16 = false;   // the fused kernel writes FP32 reads only: a BF16 read takes stream_step after the all-reduce
    for (int j = 0; j < n_reads; ++j) {
        al = al && aligned16(reads[j].out) && aligned16(reads[j].norm);
        bf16 = bf16 || reads[j].out_bf16 != nullptr || reads[j].out_mx != nullptr || reads[j].out == nullptr;
    }
    if (!al) throw std::runtime_error("mistral5 tp_ar_stream_step: 16-byte alignment required");
    const bool fast = !bf16 && (width % 128) == 0 && width <= 4096 && rows <= kBatchCap &&
                      (int64_t) rows * width <= sync.max_f32_elems;
    if (!fast) {
        if (update2) tp_add_allreduce_f32(update, update2, const_cast<float*>(update), rows * width, sync, stream);
        else bk::tp_allreduce_f32(update, const_cast<float*>(update), rows * width, sync, stream);
        stream_step(streams, update, nullptr, write, retain, max_forget, reads, n_reads, eps, rows, width, stream);
        return;
    }
    const bool p2p = sync.link == TpLink::P2P;
    if (p2p && sync.my_words == nullptr) throw std::runtime_error("mistral5 tp_ar_stream_step: the pair has no word inbox");
    TpStepArgs a{streams, update, update2, write, retain, max_forget, eps, width, n_reads, {}};
    for (int j = 0; j < n_reads; ++j) a.read[j] = reads[j];
    launch_ar_step(a, sync_args(sync), rows, p2p, cs);
    check("tp_ar_stream_step");
}

void gdp_scan_layers(const float* rec_conv, int64_t conv_layer_stride, const float* rec_ab, int64_t ab_layer_stride,
                     int64_t ld_ab, float* state, int64_t state_layer_stride, int n_layers, int rows,
                     const GdpShape& s, void* stream) {
    if (rows <= 0 || n_layers <= 0) return;
    const int warps = s.heads * kGdpV;
    const dim3 grid((unsigned) ((warps + kLayerScanWarps - 1) / kLayerScanWarps), (unsigned) n_layers);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_scan_layers_kernel<1>, grid, dim3(kLayerScanWarps * 32), 0, st, rec_conv, conv_layer_stride, rec_ab, ab_layer_stride, ld_ab, state, state_layer_stride, rows, s.heads); break;
    case 2: bk::launch_pdl(gdp_scan_layers_kernel<2>, grid, dim3(kLayerScanWarps * 32), 0, st, rec_conv, conv_layer_stride, rec_ab, ab_layer_stride, ld_ab, state, state_layer_stride, rows, s.heads); break;
    case 3: bk::launch_pdl(gdp_scan_layers_kernel<3>, grid, dim3(kLayerScanWarps * 32), 0, st, rec_conv, conv_layer_stride, rec_ab, ab_layer_stride, ld_ab, state, state_layer_stride, rows, s.heads); break;
    case 4: bk::launch_pdl(gdp_scan_layers_kernel<4>, grid, dim3(kLayerScanWarps * 32), 0, st, rec_conv, conv_layer_stride, rec_ab, ab_layer_stride, ld_ab, state, state_layer_stride, rows, s.heads); break;
    default: throw std::runtime_error("mistral5 gdp_scan_layers: 1 to 4 Householder steps");
    }
    check("gdp_scan_layers");
}

void tp_add_allreduce_f32(const float* a, const float* b, float* out, int n_elems, const basalt::kernels::TpSync& sync,
                          void* stream) {
    if (n_elems <= 0) return;
    if ((n_elems & 3) != 0 || !aligned16(a) || !aligned16(b) || !aligned16(out))
        throw std::runtime_error("mistral5 tp_add_allreduce_f32: n_elems % 4 and 16-byte alignment required");
    need_sync(sync, "tp_add_allreduce_f32");
    cudaStream_t cs = (cudaStream_t) stream;
    const int cap = sync.max_f32_elems & ~3;
    for (int off = 0; off < n_elems; off += cap) {
        const int n = std::min(cap, n_elems - off);
        const SyncArgs sa = sync_args(sync);
        if (n <= 4096) {
            bk::launch_pdl(tp_add_ar_kernel<kOneThreads, 2, false, true>, dim3(1), dim3(kOneThreads), 0, cs, a + off,
                           b + off, out + off, n, sa);
        } else {
            const int blocks = std::max(1, std::min(16, ((n >> 2) + 255) / 256));
            if (sync.link == TpLink::P2P)
                bk::launch_pdl(tp_add_ar_kernel<256, 4, true, true>, dim3(blocks), dim3(256), 0, cs, a + off, b + off,
                               out + off, n, sa);
            else
                bk::launch_pdl(tp_add_ar_kernel<256, 4, true, false>, dim3(blocks), dim3(256), 0, cs, a + off, b + off,
                               out + off, n, sa);
        }
        check("tp_add_allreduce_f32");
    }
}

void tp_mtp_sdsa_moe_ar(const float* x_in, const float* sdsa_partial, float* res_out, const float* ex_rows,
                        const float* rw, const int32_t* ids, const uint8_t* own_mask, int k, int width_e, int width_l,
                        const float* lat_norm, float eps, float* lat_out, const basalt::kernels::TpSync& sync,
                        void* stream, int rows) {
    if ((width_e & 3) != 0 || (width_l & 3) != 0 || width_e < 0 || width_l < 0 || k < 0 || k > kSlotsMax || rows < 1)
        throw std::runtime_error("mistral5 tp_mtp_sdsa_moe_ar: widths % 4, at most 16 slots and a row required");
    need_sync(sync, "tp_mtp_sdsa_moe_ar");
    cudaStream_t cs = (cudaStream_t) stream;
    if (!aligned16(x_in) || !aligned16(sdsa_partial) || !aligned16(res_out) ||
        (width_l > 0 && (!aligned16(ex_rows) || !aligned16(lat_out) || !aligned16(lat_norm))))
        throw std::runtime_error("mistral5 tp_mtp_sdsa_moe_ar: 16-byte alignment required");
    const bool fast = width_l > 0 && width_e + width_l <= 4096 && width_e + width_l <= sync.max_f32_elems;
    if (fast && rows == 1) {
        bk::launch_pdl(tp_mtp_ar_kernel<false, true>, dim3(1), dim3(kOneThreads), 0, cs, x_in, sdsa_partial, res_out,
                       ex_rows, rw, ids, own_mask, k, width_e, width_l, lat_norm, eps, lat_out, sync_args(sync));
        check("tp_mtp_sdsa_moe_ar");
        return;
    }
    // a block per row in one exchange: each row's bits are the 1-row kernel's
    if (rows > 1 && fast && (int64_t) rows * (width_e + width_l) <= sync.max_f32_elems) {
        const auto kern = sync.link == TpLink::P2P ? tp_mtp_ar_kernel<true, true> : tp_mtp_ar_kernel<true, false>;
        bk::launch_pdl(kern, dim3((unsigned) rows), dim3(kOneThreads), 0, cs, x_in, sdsa_partial, res_out, ex_rows, rw,
                       ids, own_mask, k, width_e, width_l, lat_norm, eps, lat_out, sync_args(sync));
        check("tp_mtp_sdsa_moe_ar");
        return;
    }
    if (rows > 1) throw std::runtime_error("mistral5 tp_mtp_sdsa_moe_ar: rows past the inbox");
    // too large for one exchange: the sdsa sum in inbox-sized pieces (each still x_in + (r0 + r1)), then the latent
    const int cap = std::min(sync.max_f32_elems, 4096) & ~3;
    for (int off = 0; off < width_e; off += cap)
        tp_mtp_sdsa_piece(x_in + off, sdsa_partial + off, res_out + off, std::min(cap, width_e - off), sync, cs);
    if (width_l > 0)
        tp_latent_merge_allreduce_norm(ex_rows, rw, ids, own_mask, 1, k, width_l, lat_norm, eps, lat_out, nullptr,
                                       nullptr, nullptr, nullptr, sync, stream);
}

void tp_mtp_ffn_ar_norm(const float* a, const float* b, const float* res, const float* norm, float eps, int rows,
                        int width, float* out, void* out_q, const basalt::kernels::TpSync& sync, void* stream) {
    if (rows <= 0 || width <= 0) return;
    if ((width & 3) != 0 || !aligned16(a) || !aligned16(b) || !aligned16(res) || !aligned16(norm) || !aligned16(out))
        throw std::runtime_error("mistral5 tp_mtp_ffn_ar_norm: width % 4 and 16-byte alignment required");
    need_sync(sync, "tp_mtp_ffn_ar_norm");
    cudaStream_t cs = (cudaStream_t) stream;
    const bool fast = (width % 128) == 0 && width <= 4096 && rows <= kBatchCap &&
                      (int64_t) rows * width <= sync.max_f32_elems;
    if (!fast) {
        tp_add_allreduce_f32(a, b, out, rows * width, sync, stream);
        add(out, res, out, (int64_t) rows * width, stream);
        bk::rms_norm_rows(out, norm, rows, width, eps, out, stream);
        if (out_q) bk::native_quantize_q8_1(out, out_q, width, rows, stream);
        return;
    }
    const dim3 grid((unsigned) rows), thr((unsigned) (width >> 2));
    if (rows == 1)
        bk::launch_pdl(tp_mtp_ffn_ar_norm_kernel<false, true>, grid, thr, 0, cs, a, b, res, norm, eps, width, out,
                       out_q, sync_args(sync));
    else if (sync.link == TpLink::P2P)
        bk::launch_pdl(tp_mtp_ffn_ar_norm_kernel<true, true>, grid, thr, 0, cs, a, b, res, norm, eps, width, out,
                       out_q, sync_args(sync));
    else
        bk::launch_pdl(tp_mtp_ffn_ar_norm_kernel<true, false>, grid, thr, 0, cs, a, b, res, norm, eps, width, out,
                       out_q, sync_args(sync));
    check("tp_mtp_ffn_ar_norm");
}

void f32_to_bf16_strided(const float* x, int64_t ldx, uint16_t* y, int rows, int64_t cols, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const dim3 grid((unsigned) std::min<int64_t>((cols + 255) / 256, 64), (unsigned) std::min(rows, 65535));
    bk::launch_pdl(f32_to_bf16_strided_kernel, grid, dim3(256), 0, (cudaStream_t) stream, x, ldx, y, rows, cols);
    check("f32_to_bf16_strided");
}

void bf16_to_f32_bulk(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(bf16_to_f32_bulk_kernel, dim3(elems_grid(n, 256)), dim3(256), 0, (cudaStream_t) stream, x, y, n);
    check("bf16_to_f32_bulk");
}

void rms_norm_bf16_halves_kshard(const uint16_t* lo, const uint16_t* hi, const float* norm, int rows, int width,
                                 int rank, float eps, uint16_t* out_bf16, void* stream) {
    if (rows <= 0 || width <= 0) return;
    if ((width & 7) != 0 || !aligned16(norm))
        throw std::runtime_error("mistral5 rms_norm_bf16_halves_kshard: width % 8 and 16-byte norm required");
    bk::launch_pdl(rms_norm_bf16_halves_kshard_kernel, dim3(rows), dim3(kRowThreads), 0, (cudaStream_t) stream, lo, hi,
                   norm, width, rank, eps, out_bf16);
    check("rms_norm_bf16_halves_kshard");
}

void add(const float* a, const float* b, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(add_kernel, dim3(elems_grid(n, 256)), dim3(256), 0, (cudaStream_t) stream, a, b, y, n);
    check("add");
}

void split_peer_ids(const int32_t* ids, const uint8_t* on_peer, int32_t* ids_main, int32_t* ids_peer, int n,
                    void* stream) {
    if (n <= 0) return;
    split_peer_ids_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(ids, on_peer, ids_main, ids_peer, n);
    check("split_peer_ids");
}

void latent_peer_sum(const float* e, const float* w, const int32_t* ids_peer, int rows, int k, int width, float* out,
                     void* stream) {
    if (rows <= 0) return;
    if (k > kSlotsMax) throw std::runtime_error("mistral5 latent_peer_sum: more than 16 slots a row");
    latent_peer_sum_kernel<<<rows, kRowThreads, 0, (cudaStream_t) stream>>>(e, w, ids_peer, k, width, out);
    check("latent_peer_sum");
}

}  // namespace basalt::models::mistral5
