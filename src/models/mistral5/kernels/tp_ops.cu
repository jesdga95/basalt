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
#include "basalt/throw.hpp"
#include "tp_exchange.cuh"
#include "../../../kernels/cuda/philox.cuh"

namespace basalt::models::mistral5 {
namespace {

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

// Drawn-draft variant of tp_draft_screen_reduce_kernel over MxScreenTopkPartial (48 bytes: {ids[4], ex[4],
// lse_m, lse_sum, pad} as three float4s), rank 0's partial first on both ranks (its slots then rank 1's).
// Phase 1 exchanges the partials exactly as the top-1 reduce; the merge and the top-1 confidence are
// replicated. Rank 0 then tempers per row, aggregates duplicate token ids, draws (`kPhiloxDraft`, counter
// (launch_seq << 32) | (counter0 + step)), writes its q row, and phase 2 publishes the drawn id through a
// second two-sided epoch handshake (tp_broadcast_i32_kernel's shape) before either rank writes out_id.
__global__ void __launch_bounds__(32)
tp_draft_screen_reduce_topk_kernel(const float4* __restrict__ local, int32_t* out_id, float* out_prob,
                                   int32_t* __restrict__ q_ids, float* __restrict__ q_p,
                                   const TpDraftDrawParams* __restrict__ prm, int step, SyncArgs sa) {
    bk::pdl_wait();
    if (threadIdx.x != 0) return;
    const float4 mine0 = ld_cg_v4_f32(local), mine1 = ld_cg_v4_f32(local + 1), mine2 = ld_cg_v4_f32(local + 2);
    const uint64_t ep = next_epoch<false>(sa.my_epoch);
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    float4* peer_v = reinterpret_cast<float4*>(sa.peer_recv + (size_t) slot * sa.stride);
    st_wt_v4_f32(peer_v, mine0);
    st_wt_v4_f32(peer_v + 1, mine1);
    st_wt_v4_f32(peer_v + 2, mine2);
    __threadfence_system();
    st_release_sys_u64(sa.peer_sig, ep);
    if (!spin_wait_sig(sa.my_sig, ep, sa.abort_flag, sa.timeout_flag)) return;
    const float4* my_v = reinterpret_cast<const float4*>(sa.my_recv + (size_t) slot * sa.stride);
    const float4 peer0 = ld_cg_v4_f32(my_v), peer1 = ld_cg_v4_f32(my_v + 1), peer2 = ld_cg_v4_f32(my_v + 2);
    const float4 a0 = sa.rank == 0 ? mine0 : peer0, a1 = sa.rank == 0 ? mine1 : peer1, a2 = sa.rank == 0 ? mine2 : peer2;
    const float4 b0 = sa.rank == 0 ? peer0 : mine0, b1 = sa.rank == 0 ? peer1 : mine1, b2 = sa.rank == 0 ? peer2 : mine2;
    const int32_t ids[8] = {__float_as_int(a0.x), __float_as_int(a0.y), __float_as_int(a0.z), __float_as_int(a0.w),
                            __float_as_int(b0.x), __float_as_int(b0.y), __float_as_int(b0.z), __float_as_int(b0.w)};
    const float exs[8] = {a1.x, a1.y, a1.z, a1.w, b1.x, b1.y, b1.z, b1.w};
    float best = __int_as_float(0xff800000);
    for (int i = 0; i < 8; ++i) best = fmaxf(best, exs[i] == exs[i] ? exs[i] : best);
    float prob = 1.0f;
    if (isfinite(best)) {
        const float m = fmaxf(a2.x, b2.x);
        const float s = (a2.y > 0.f ? a2.y * expf(a2.x - m) : 0.f) + (b2.y > 0.f ? b2.y * expf(b2.x - m) : 0.f);
        prob = s > 0.f ? expf(best - m) / s : 1.0f;
    }
    int32_t drawn = 0;
    if (sa.rank == 0) {
        const float temp = prm->temperature > 0.f ? prm->temperature : 1.0f;
        float max_ex = __int_as_float(0xff800000);
        for (int i = 0; i < 8; ++i) if (isfinite(exs[i])) max_ex = fmaxf(max_ex, exs[i]);
        int32_t uniq[8];
        float mass[8];
        int u = 0;
        float total = 0.0f;
        if (isfinite(max_ex)) {
            const float inv_t = 1.0f / temp;
            for (int i = 0; i < 8; ++i) {
                if (!isfinite(exs[i])) continue;
                const float w = expf((exs[i] - max_ex) * inv_t);
                int at = -1;
                for (int j = 0; j < u; ++j) at = uniq[j] == ids[i] ? j : at;
                if (at < 0) { uniq[u] = ids[i]; mass[u] = w; ++u; }
                else mass[at] += w;
                total += w;
            }
        }
        if (u > 0 && total > 0.0f) {
            // Publish (and draw from) the top-4 unique tokens by tempered mass, renormalized: the draw
            // distribution is exactly the published proposal the verifier sees.
            int32_t sel[4];
            float sm[4];
            int ns = 0;
            bool used[8] = {};
            for (int s = 0; s < 4 && s < u; ++s) {
                int bj = -1;
                float bm = -1.0f;
                for (int j = 0; j < u; ++j)
                    if (!used[j] && mass[j] > bm) { bm = mass[j]; bj = j; }
                used[bj] = true;
                sel[ns] = uniq[bj];
                sm[ns] = bm;
                ++ns;
            }
            float tot4 = 0.0f;
            for (int s = 0; s < ns; ++s) tot4 += sm[s];
            const uint64_t counter =
                (prm->launch_seq << 32) | (uint32_t) (prm->counter0 + (uint64_t) (uint32_t) step);
            const float thr = bk::philox_uniform(prm->seed, counter, bk::kPhiloxDraft) * tot4;
            float cum = 0.0f;
            drawn = sel[ns - 1];
            for (int j = 0; j < ns; ++j) {
                cum += sm[j];
                if (thr < cum) { drawn = sel[j]; break; }
            }
            if (q_ids && q_p)
                for (int s = 0; s < 4; ++s) {
                    q_ids[s] = s < ns ? sel[s] : -1;
                    q_p[s] = s < ns ? sm[s] / tot4 : 0.0f;
                }
        } else if (q_ids && q_p) {
            for (int s = 0; s < 4; ++s) { q_ids[s] = -1; q_p[s] = 0.0f; }
        }
    }
    // Phase 2: rank 0 publishes the drawn id (two-sided rendezvous, abort-aware) before either rank consumes it.
    const uint64_t ep2 = next_epoch<false>(sa.my_epoch);
    const int slot2 = (int) (ep2 & (TpSync::kSlots - 1));
    if (sa.rank == 0)
        st_wt_v4_f32(reinterpret_cast<float4*>(sa.peer_recv + (size_t) slot2 * sa.stride),
                     make_float4(__int_as_float(drawn), 0.f, 0.f, 0.f));
    __threadfence_system();
    st_release_sys_u64(sa.peer_sig, ep2);
    if (!spin_wait_sig(sa.my_sig, ep2, sa.abort_flag, sa.timeout_flag)) return;
    if (sa.rank == 1)
        drawn = __float_as_int(
            ld_cg_v4_f32(reinterpret_cast<const float4*>(sa.my_recv + (size_t) slot2 * sa.stride)).x);
    *out_id = drawn;
    if (out_prob) *out_prob = prob;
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
        basalt::throw_runtime("mistral5 %s: the pair has no FP32 inbox", what);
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
    if (k < 0 || k > kSlotsMax) basalt::throw_runtime("mistral5 latent_masked_sum: more than 16 slots a row");
    bk::launch_pdl(latent_masked_sum_kernel, dim3(rows), dim3(kRowThreads), 0, (cudaStream_t) stream, e, w, ids, own_mask,
                   k, width, out);
    check("latent_masked_sum");
}

void tp_latent_merge_allreduce_norm(const float* e, const float* w, const int32_t* ids, const uint8_t* own_mask,
                                    int rows, int k, int width, const float* norm, float eps, float* out,
                                    const unsigned long long* ring_tab, const float* host_rows, MoeBell* bell,
                                    const uint32_t* seq, const basalt::kernels::TpSync& sync, void* stream) {
    if (rows <= 0 || width <= 0) return;
    if (k < 0 || k > kSlotsMax) basalt::throw_runtime("mistral5 tp_latent_merge_allreduce_norm: more than 16 slots a row");
    need_sync(sync, "tp_latent_merge_allreduce_norm");
    cudaStream_t cs = (cudaStream_t) stream;
    if (!norm || !aligned16(e) || !aligned16(out) || !aligned16(norm) || (bell != nullptr && !aligned16(host_rows)))
        basalt::throw_runtime("mistral5 tp_latent_merge_allreduce_norm: non-null norm and 16-byte alignment required");
    constexpr int kChunk = 16;
    if (!(k >= 1 && (width & 3) == 0 && width <= 4096 && (int64_t) std::min(rows, kChunk) * width <= sync.max_f32_elems)) {
        if (bell != nullptr) moe_merge(ids, rows, k, ring_tab, host_rows, const_cast<float*>(e), width, bell, seq, stream);
        latent_masked_sum(e, w, ids, own_mask, rows, k, width, out, stream);
        bk::tp_allreduce_f32(out, out, rows * width, sync, stream);
        bk::rms_norm_rows(out, norm, rows, width, eps, out, stream);
        check("tp_latent_merge_allreduce_norm"); return;
    }
    const SyncArgs sa = sync_args(sync);
    const bool merge = bell != nullptr && ring_tab != nullptr && host_rows != nullptr && seq != nullptr;
    if (merge && rows > kChunk) moe_merge(ids, rows, k, ring_tab, host_rows, const_cast<float*>(e), width, bell, seq, stream);
    const bool fm = merge && rows <= kChunk, p2p = sync.link == TpLink::P2P;
    for (int r0 = 0; r0 < rows; r0 += kChunk) {
        const int nr = std::min(kChunk, rows - r0);
        auto go = [&](auto fn, const unsigned long long* rt, const float* hr, MoeBell* bl, const uint32_t* sq) {
            bk::launch_pdl(fn, dim3(nr), dim3(kRowThreads), 0, cs, e + (size_t) r0 * k * width, w + (size_t) r0 * k,
                           ids + (size_t) r0 * k, own_mask, k, width, norm, eps, out + (size_t) r0 * width, rt, hr, bl, sq, sa);
        };
        if (fm) go(nr == 1 ? tp_latent_ar_norm_kernel<false, true, true> : p2p ? tp_latent_ar_norm_kernel<true, true, true> : tp_latent_ar_norm_kernel<true, false, true>, ring_tab, host_rows, bell, seq);
        else go(nr == 1 ? tp_latent_ar_norm_kernel<false, true, false> : p2p ? tp_latent_ar_norm_kernel<true, true, false> : tp_latent_ar_norm_kernel<true, false, false>, nullptr, nullptr, nullptr, nullptr);
    }
    check("tp_latent_merge_allreduce_norm");
}

void tp_broadcast_i32(int32_t* val, const basalt::kernels::TpSync& sync, void* stream, int n) {
    need_sync(sync, "tp_broadcast_i32");
    if (n < 1 || n > 128 || n > sync.max_f32_elems) basalt::throw_runtime("mistral5 tp_broadcast_i32: 1 to 128 values");
    bk::launch_pdl(tp_broadcast_i32_kernel, dim3(1), dim3(32), 0, (cudaStream_t) stream, val, n, sync_args(sync));
    check("tp_broadcast_i32");
}

void tp_accept_row(const int32_t* pick, const int32_t* tok, int rows, const float* h, int width, float* out,
                   int32_t* a_out, void* stream) {
    if (rows < 1 || (width & 3) != 0 || !aligned16(h) || !aligned16(out))
        basalt::throw_runtime("mistral5 tp_accept_row: rows >= 1, width %% 4 and 16-byte rows required");
    bk::launch_pdl(tp_accept_row_kernel, dim3(1), dim3(256), 0, (cudaStream_t) stream, pick, tok, rows, h, width, out, a_out);
    check("tp_accept_row");
}

void tp_draft_screen_reduce(const void* local_partial, int32_t* out_id, float* out_prob,
                            const basalt::kernels::TpSync& sync, void* stream) {
    need_sync(sync, "tp_draft_screen_reduce");
    if (!aligned16(local_partial)) basalt::throw_runtime("mistral5 tp_draft_screen_reduce: 16-byte partial required");
    bk::launch_pdl(tp_draft_screen_reduce_kernel, dim3(1), dim3(32), 0, (cudaStream_t) stream,
                   (const float4*) local_partial, out_id, out_prob, sync_args(sync));
    check("tp_draft_screen_reduce");
}

void tp_draft_screen_reduce_topk(const void* local_partial, int32_t* out_id, float* out_prob, int32_t* q_ids,
                                 float* q_p, const TpDraftDrawParams* params, int step,
                                 const basalt::kernels::TpSync& sync, void* stream) {
    need_sync(sync, "tp_draft_screen_reduce_topk");
    if (!aligned16(local_partial))
        basalt::throw_runtime("mistral5 tp_draft_screen_reduce_topk: 16-byte partial required");
    bk::launch_pdl(tp_draft_screen_reduce_topk_kernel, dim3(1), dim3(32), 0, (cudaStream_t) stream,
                   (const float4*) local_partial, out_id, out_prob, q_ids, q_p, params, step, sync_args(sync));
    check("tp_draft_screen_reduce_topk");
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
        basalt::throw_runtime("mistral5 tp_ar_stream_step: bad arguments");
    need_sync(sync, "tp_ar_stream_step");
    cudaStream_t cs = (cudaStream_t) stream;
    bool al = aligned16(streams) && aligned16(update) && (!update2 || aligned16(update2));
    bool bf16 = false;   // the fused kernel writes FP32 reads only: a BF16 read takes stream_step after the all-reduce
    for (int j = 0; j < n_reads; ++j) {
        al = al && aligned16(reads[j].out) && aligned16(reads[j].norm);
        bf16 = bf16 || reads[j].out_bf16 != nullptr || reads[j].out_mx != nullptr || reads[j].out == nullptr;
    }
    if (!al) basalt::throw_runtime("mistral5 tp_ar_stream_step: 16-byte alignment required");
    constexpr int kChunk = 16;
    const bool fast = !bf16 && (width % 128) == 0 && width <= 4096 && (int64_t) std::min(rows, kChunk) * width <= sync.max_f32_elems;
    if (!fast) {
        if (update2) tp_add_allreduce_f32(update, update2, const_cast<float*>(update), rows * width, sync, stream);
        else bk::tp_allreduce_f32(update, const_cast<float*>(update), rows * width, sync, stream);
        stream_step(streams, update, nullptr, write, retain, max_forget, reads, n_reads, eps, rows, width, stream);
        return;
    }
    const bool p2p = sync.link == TpLink::P2P;
    if (p2p && sync.my_words == nullptr) basalt::throw_runtime("mistral5 tp_ar_stream_step: the pair has no word inbox");
    for (int r0 = 0; r0 < rows; r0 += kChunk) {
        TpStepArgs a{streams + (size_t) r0 * kStreams * width, update + (size_t) r0 * width,
                     update2 ? update2 + (size_t) r0 * width : nullptr, write, retain, max_forget, eps, width, n_reads, {}};
        for (int j = 0; j < n_reads; ++j) {
            a.read[j] = reads[j]; a.read[j].out += (size_t) r0 * width;
            if (reads[j].out_q) a.read[j].out_q = static_cast<Q81*>(reads[j].out_q) + (size_t) r0 * (width >> 5);
        }
        launch_ar_step(a, sync_args(sync), std::min(kChunk, rows - r0), p2p, cs);
    }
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
    default: basalt::throw_runtime("mistral5 gdp_scan_layers: 1 to 4 Householder steps");
    }
    check("gdp_scan_layers");
}

void tp_add_allreduce_f32(const float* a, const float* b, float* out, int n_elems, const basalt::kernels::TpSync& sync,
                          void* stream) {
    if (n_elems <= 0) return;
    if ((n_elems & 3) != 0 || !aligned16(a) || !aligned16(b) || !aligned16(out))
        basalt::throw_runtime("mistral5 tp_add_allreduce_f32: n_elems %% 4 and 16-byte alignment required");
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
        basalt::throw_runtime("mistral5 tp_mtp_sdsa_moe_ar: widths %% 4, at most 16 slots and a row required");
    need_sync(sync, "tp_mtp_sdsa_moe_ar");
    cudaStream_t cs = (cudaStream_t) stream;
    if (!aligned16(x_in) || !aligned16(sdsa_partial) || !aligned16(res_out) ||
        (width_l > 0 && (!aligned16(ex_rows) || !aligned16(lat_out) || !aligned16(lat_norm))))
        basalt::throw_runtime("mistral5 tp_mtp_sdsa_moe_ar: 16-byte alignment required");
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
    if (rows > 1) basalt::throw_runtime("mistral5 tp_mtp_sdsa_moe_ar: rows past the inbox");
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
        basalt::throw_runtime("mistral5 tp_mtp_ffn_ar_norm: width %% 4 and 16-byte alignment required");
    need_sync(sync, "tp_mtp_ffn_ar_norm");
    cudaStream_t cs = (cudaStream_t) stream;
    constexpr int kChunk = 32;
    if (!((width % 128) == 0 && width <= 4096 && (int64_t) std::min(rows, kChunk) * width <= sync.max_f32_elems)) {
        tp_add_allreduce_f32(a, b, out, rows * width, sync, stream);
        add(out, res, out, (int64_t) rows * width, stream);
        bk::rms_norm_rows(out, norm, rows, width, eps, out, stream);
        if (out_q) bk::native_quantize_q8_1(out, out_q, width, rows, stream);
        return;
    }
    const SyncArgs sa = sync_args(sync);
    const dim3 thr((unsigned) (width >> 2));
    for (int r0 = 0; r0 < rows; r0 += kChunk) {
        const int nr = std::min(kChunk, rows - r0);
        const size_t off = (size_t) r0 * width;
        void* oq = out_q ? static_cast<Q81*>(out_q) + (size_t) r0 * (width >> 5) : nullptr;
        auto fn = nr == 1 ? tp_mtp_ffn_ar_norm_kernel<false, true> : sync.link == TpLink::P2P ? tp_mtp_ffn_ar_norm_kernel<true, true> : tp_mtp_ffn_ar_norm_kernel<true, false>;
        bk::launch_pdl(fn, dim3((unsigned) nr), thr, 0, cs, a + off, b + off, res + off, norm, eps, width, out + off, oq, sa);
    }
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
        basalt::throw_runtime("mistral5 rms_norm_bf16_halves_kshard: width %% 8 and 16-byte norm required");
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
    if (k > kSlotsMax) basalt::throw_runtime("mistral5 latent_peer_sum: more than 16 slots a row");
    latent_peer_sum_kernel<<<rows, kRowThreads, 0, (cudaStream_t) stream>>>(e, w, ids_peer, k, width, out);
    check("latent_peer_sum");
}

}  // namespace basalt::models::mistral5
