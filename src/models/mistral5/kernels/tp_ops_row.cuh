// src/models/mistral5/kernels/tp_ops_row.cuh - row-gather, broadcast, and accept kernels extracted from tp_ops.cu.
#pragma once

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
            bk::fence_acquire_system();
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
    bk::pdl_wait();
    __shared__ uint64_t s_ep;
    __shared__ uint32_t s_host_ok;
    const int tid = threadIdx.x;
    const int64_t r = blockIdx.x;
    if (tid == 0) {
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
    bk::pdl_launch_dependents();
    const bool failed = tid == 0 &&
        !exchange<kMulti, kP2P>(ep, sa.my_epoch, sa.my_sig, sa.peer_sig, sa.arrive_cnt, sa.local_ready, sa.abort_flag,
                               sa.timeout_flag);
    if (__syncthreads_or(failed)) return;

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

