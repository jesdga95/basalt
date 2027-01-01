// src/kernels/cuda/tp_allreduce_kernels.cuh - CUDA kernels and DMA rendezvous helpers for tp_allreduce.cu.
// Included inside tp_allreduce.cu anonymous namespace.
#pragma once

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

// The same sum, bit for bit, for 1..8 rows of 2,048 over host memory (TpSync::my_lines).  PCIe keeps a read request
// behind the writes posted before it, so a card that sends its whole partial first reads the peer's only once the link is
// drained.  Here a thread sends a step, asks for the peer's same step and waits for it before it sends the next one: few
// writes are ever queued, and both directions of the link run at once.  No fence and no signal: a word holds two FP32 and
// lends its top bit to the turn's tag; the 32 lent bits of a warp travel in a word of their own, with the turn.
// A thread stores only sums of values it loaded itself, so `out` may be `in_local` without a signal between the blocks.
// Block b of a card waits for block b of the other, so the four must be on the card at the same time; if they are not, a
// wait ends at its time limit and the failure is reported.  A block that misses a word stores nothing.  The others may
// have stored their part: the wait that gave up marks the pair as failed and the host drops the window, as after a flag
// that never came.
__global__ void __launch_bounds__(512)
tp_allreduce_f32_lines_kernel(const float* in_local, float* out, const uint64_t* my_ring, uint64_t* peer_ring, int n_words,
                              int rank, uint64_t* epoch, const uint32_t* abort_flag, uint32_t* timeout_flag) {
    // a step is a word for each thread of four blocks of 512; it goes out once the peer's step before it is in
    constexpr int kSteps = 4, kStride = 2048;
    static_assert(kStride == 512 * TpSync::kLineBlocks && 2 * kSteps * kStride == TpSync::kLineRows * TpSync::kLineWidth,
                  "the blocks and the steps cover the widest window");
    constexpr uint64_t kTop = 1ull << 63;
    __shared__ uint64_t s_ep;
    __shared__ uint32_t s_lent[kSteps * 16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, first = blockIdx.x * 512 + tid;
    pdl_wait();
    if (tid == 0) {
        s_ep = epoch[blockIdx.x] + 1;
        epoch[blockIdx.x] = s_ep;
    }
    uint64_t mine[kSteps], theirs[kSteps], lent = 0;
#pragma unroll
    for (int k = 0; k < kSteps; ++k)
        if (first + kStride * k < n_words) mine[k] = reinterpret_cast<const uint64_t*>(in_local)[first + kStride * k];
#pragma unroll
    for (int k = 0; k < kSteps; ++k)
        if (first + kStride * k < n_words) {
            const uint32_t m = __ballot_sync(0xffffffffu, (mine[k] >> 63) != 0);
            if (lane == 0) s_lent[16 * k + warp] = m;
        }
    __syncthreads();
    // the input is read: the next kernel may stage its constant weights during the exchange (it waits at pdl_wait
    // before it reads `out`)
    pdl_launch_dependents();
    const uint64_t ep = s_ep, turn = (uint32_t) ((ep + TpSync::kSlots - 1) / TpSync::kSlots), tag = turn & 1;
    const size_t slot = (size_t) (ep & (TpSync::kSlots - 1)) * (size_t) (n_words + n_words / 32);
    uint64_t* const peer = peer_ring + slot;
    const uint64_t* const own = my_ring + slot;
    // the lent bits' word this thread carries: step tid / 16, warp tid % 16 of this block
    const int lent_at = n_words + blockIdx.x * 16 + (tid & 15) + (kStride >> 5) * (tid >> 4);
    const bool carries = tid < kSteps * 16 && (int) blockIdx.x * 512 + 32 * (tid & 15) + kStride * (tid >> 4) < n_words;
    bool ok = true;
    // a thread that gave up waits for nothing more, but goes on sending: the other card still gets all its words
    const auto await = [&](const uint64_t* p, uint64_t& v, auto here) {
        if (!ok || here(v)) return;
        const uint64_t t0 = global_ns();
        uint32_t spins = 0;
        while (!here(v = ld_relaxed_sys_u64(p))) {
            if ((++spins & 1023u) == 0u && (doorbell_load_relaxed(abort_flag) != 0u || (global_ns() - t0) > kTimeoutNs)) {
                give_up(abort_flag, timeout_flag);
                ok = false;
                return;
            }
        }
    };
    const auto tagged = [&](uint64_t v) { return (v >> 63) == tag; };
    if (carries) st_relaxed_sys_u64(peer + lent_at, turn << 32 | s_lent[tid]);
#pragma unroll
    for (int k = 0; k < kSteps; ++k) {
        const int i = first + kStride * k;
        if (i < n_words) {
            if (k > 0) await(own + i - kStride, theirs[k - 1], tagged);
            st_relaxed_sys_u64(peer + i, (mine[k] & ~kTop) | tag << 63);
            theirs[k] = ld_relaxed_sys_u64(own + i);
        }
    }
    if (carries) lent = ld_relaxed_sys_u64(own + lent_at);
#pragma unroll
    for (int k = 0; k < kSteps; ++k)
        if (first + kStride * k < n_words) await(own + first + kStride * k, theirs[k], tagged);
    if (carries) {
        await(own + lent_at, lent, [&](uint64_t v) { return (v >> 32) == turn; });
        s_lent[tid] = (uint32_t) lent;
    }
    if (__syncthreads_or(!ok)) return;
#pragma unroll
    for (int k = 0; k < kSteps; ++k) {
        const int i = first + kStride * k;
        if (i < n_words) {
            const uint64_t b = (theirs[k] & ~kTop) | (uint64_t) (s_lent[16 * k + warp] >> lane & 1u) << 63;
            const float2 x = make_float2(__uint_as_float((uint32_t) mine[k]), __uint_as_float((uint32_t) (mine[k] >> 32)));
            const float2 y = make_float2(__uint_as_float((uint32_t) b), __uint_as_float((uint32_t) (b >> 32)));
            reinterpret_cast<float2*>(out)[i] = rank == 0 ? make_float2(x.x + y.x, x.y + y.y) : make_float2(y.x + x.x, y.y + x.y);
        }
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
    // (`sent`, `posted`, `summed`) of each sliced prompt all-reduce epoch and the one before a prompt exchange (`met`,
    // then rank 0's `led`).
    struct alignas(64) Rank {
        std::atomic<uint64_t> sent{0};
        std::atomic<uint64_t> posted{0};
        std::atomic<uint64_t> summed{0};   // each rank queued this epoch's pushes (recorded sl_push_ev)
        std::atomic<uint64_t> met{0};      // each rank's host stands before this exchange (tp_allreduce_f32_met)
        std::atomic<uint64_t> led{0};      // rank 0 queued this exchange's kernel; rank 1 queues its own after it
    } r[2];
};

// both ranks' host threads at epoch `ep` of `field`; false when the sync was aborted
bool rendezvous(TpDmaBarrier& bar, std::atomic<uint64_t> TpDmaBarrier::Rank::*field, int rank, uint64_t ep,
                const uint32_t* h_abort) {
    (bar.r[rank].*field).store(ep, std::memory_order_release);
    while ((bar.r[1 - rank].*field).load(std::memory_order_acquire) < ep) {
        if (h_abort && std::atomic_ref<const uint32_t>(*h_abort).load(std::memory_order_acquire)) return false;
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
