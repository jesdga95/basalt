// src/models/qwen4exp/kernels/dec_moe_kernels.cuh - the decode MoE tail's route, stage, wait and test kernels (one TU: dec_moe.cu), on dec_moe.cuh's device code.
#pragma once

namespace basalt::kernels {
namespace {

// One 64-row by eight-entry window. A VRAM expert occurs at most once per row. Its
// two masks give the rank of any entry in routing order, independent of the atomics.
// Only the first entry contributes to the exclusive scan of (groups, entries).
__device__ __forceinline__ void linear_groups(int e, bool here, int tid, int32_t* first, int32_t* groups, int32_t* pos, int32_t* start,
                                              int32_t* ng, int32_t* ne) {
    __shared__ int owner[256], base[256], warp_sum[16];
    __shared__ unsigned masks[512];
    const int t = tid >> 3, lane = tid & 31, warp = tid >> 5;
    if (tid < 256) owner[tid] = 512;
    masks[tid] = 0;
    __syncthreads();
    if (here) {
        atomicMin(&owner[e], tid);
        atomicOr(&masks[2 * e + (t >> 5)], 1u << (t & 31));
    }
    __syncthreads();
    const bool lead = here && owner[e] == tid;
    int rank = 0, n = 0;
    if (here) {
        const unsigned lo = masks[2 * e], hi = masks[2 * e + 1];
        rank = (t >= 32 ? __popc(lo) : 0) + __popc((t >= 32 ? hi : lo) & ((1u << (t & 31)) - 1u));
        n = __popc(lo) + __popc(hi);
    }
    first[tid] = lead;
    // One packed sum is safe: at most 512 entries in the low half and 256 groups in the high.
    const int add = lead ? 65536 + n : 0;
    int sum = add;
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const int x = __shfl_up_sync(0xffffffffu, sum, i);
        if (lane >= i) sum += x;
    }
    if (lane == 31) warp_sum[warp] = sum;
    __syncthreads();
    int prefix = sum - add;
    for (int i = 0; i < warp; ++i) prefix += warp_sum[i];
    if (lead) {
        groups[tid] = prefix >> 16;
        start[prefix >> 16] = base[e] = prefix & 65535;
    }
    if (tid == 511) {
        const int total = prefix + add;
        *ng = total >> 16;
        start[total >> 16] = *ne = total & 65535;
    }
    __syncthreads();
    pos[tid] = here ? base[e] + rank : -1;
}

// Block 0 plans CUDA0's groups and publishes the ring's header; the other blocks quantize the FFN input (256 values
// each) into the device q8_1 rows and, for the tiers that need them, into mapped memory.  The last block to finish
// rings both doorbells.  Mode 1 keeps only the plan and the device rows, mode 2 only the ring (DmRouteArgs::mode).
template <int Threads>
__global__ void __launch_bounds__(Threads) dm_route_kernel(DmRouteArgs a) {
    __shared__ int32_t s_ids[Threads], s_kind[Threads], s_first[Threads], s_cnt[Threads], s_gstart[Threads];
    __shared__ int32_t s_gidx[Threads], s_pos[Threads];
    __shared__ int32_t s_ncpu, s_npeer, s_ng, s_ne, s_nx[kDmMaxX];
    if (a.sh_gw != nullptr) pdl_trigger();   // the next kernel may start (only weights before its wait)
    const int tid = (int) threadIdx.x, n = a.n_tok * a.k;
    pdl_wait();   // DEC_PDL2: launched during the router's tail
    // Each secondary CTA covers one contiguous part of a token. The CPU dispatch
    // quantizes only rows with a CPU entry. The predictor still gets every q8 row.
    if (Threads == kDmLinearCap && a.mode == 2 && blockIdx.x != 0) {
        const int first = ((int) blockIdx.x - 1) / 8 * 8;
        bool cpu = false;
        if (tid == 0) s_npeer = 0;
        if (tid < 8) {
            const int id = a.ids[first + tid];
            cpu = id < 0 || id >= a.n_expert || a.res0[id] < 0;
            for (int j = 0; j < tid && !cpu; ++j) cpu = a.ids[first + j] == id;
        }
        const int needed = __syncthreads_or(cpu);
        if (tid == 0) s_ncpu = needed;
        __syncthreads();
    } else {
        if (tid == 0) { s_ncpu = 0; s_npeer = 0; }
        if (tid < kDmMaxX) s_nx[tid] = 0;
        if (tid < n) s_ids[tid] = a.ids[tid];
        __syncthreads();
        if (tid < n) {
            const int32_t e = s_ids[tid];
            // an id past the table or repeated within its token goes to the CPU pool: a device group then holds at most
            // one entry per token (at most the window rows; the persistent kernels run a longer group as tiles)
            bool ok = e >= 0 && e < a.n_expert;
            for (int j = tid - tid % a.k; ok && j < tid; ++j) ok = s_ids[j] != e;
            s_kind[tid] = ok ? dm_tier(a, e) : -1;
        }
        __syncthreads();
        if (a.peer_cap > 0) {   // the peer's groups past peer_cap (distinct ids in routing order) go to the CPU pool
            __shared__ int32_t s_pf[Threads];
            int first = tid;
            const bool pe = tid < n && s_kind[tid] == 2;
            if (pe)
                for (int j = 0; j < tid; ++j)
                    if (s_ids[j] == s_ids[tid] && s_kind[j] == 2) { first = j; break; }
            if (tid < Threads) s_pf[tid] = pe && first == tid;
            __syncthreads();
            int rank = 0;
            if (pe)
                for (int j = 0; j < first; ++j) rank += s_pf[j];
            __syncthreads();
            if (pe && rank >= a.peer_cap) s_kind[tid] = -1;
            __syncthreads();
        }
        if (tid < n) {
            if (s_kind[tid] < 0) atomicAdd(&s_ncpu, 1);
            else if (s_kind[tid] == 2) atomicAdd(&s_npeer, 1);
            else if (s_kind[tid] >= 3) atomicAdd(&s_nx[s_kind[tid] - 3], 1);
        }
        __syncthreads();
    }
    int npeers = s_npeer;   // every peer's entries
    for (int q = 0; q < a.n_x; ++q) npeers += s_nx[q];
    const bool plan = a.mode != 2, pub = a.mode != 1;
    if (blockIdx.x == 0 && !plan) {   // the ring's header only
        if (tid < n) {
            a.ring_m->ids[tid] = s_ids[tid];
            a.ring_m->kind[tid] = s_kind[tid];
            if (a.kinds) a.plan->kind[tid] = s_kind[tid];
        }
        if (a.kinds && tid == 0) {
            a.plan->counts[2] = npeers;
            a.plan->counts[3] = s_ncpu;
        }
        const int ne = n - s_ncpu - npeers;
        if (tid == 0) {
            DmRing* r = a.ring_m;
            r->n_tok = a.n_tok;
            r->layer = a.layer;
            r->n_vram = ne;
            r->n_peer = s_npeer;
            r->n_cpu = s_ncpu;
        }
        dm_xring_headers(a, s_ids, s_kind, n, tid, s_nx, ne, s_ncpu);
    } else if (blockIdx.x == 0) {
        DmPlan* p = a.plan;
        if constexpr (Threads == kDmLinearCap)
            linear_groups(s_ids[tid], s_kind[tid] == 0, tid, s_first, s_gidx, s_pos, p->start, &s_ng, &s_ne);
        else
            dm_group(s_ids, s_kind, n, 0, tid, s_first, s_cnt, s_gstart, s_gidx, s_pos, p->start, &s_ng, &s_ne);
        if (tid < n) {
            const int32_t kd = s_kind[tid];
            p->kind[tid] = kd;
            if (kd == 0) {
                p->dst[s_pos[tid]] = tid;
                p->tok[s_pos[tid]] = tid / a.k;
                if (s_first[tid]) {
                    const int32_t slot = a.res0[s_ids[tid]];
                    p->ptr[s_gidx[tid]] = (unsigned long long) (a.cache_base + (a.slot_off ? (size_t) a.slot_off[slot]
                                                                                              : (size_t) slot * (size_t) a.blob));
                }
            }
            if (pub) {
                a.ring_m->ids[tid] = s_ids[tid];
                a.ring_m->kind[tid] = kd;
            }
        }
        if (tid == 0) {
            p->counts[0] = s_ng;
            p->counts[1] = s_ne;
            p->counts[2] = npeers;
            p->counts[3] = s_ncpu;
        }
        if (tid == 0 && pub) {
            DmRing* r = a.ring_m;
            r->n_tok = a.n_tok;
            r->layer = a.layer;
            r->n_vram = s_ne;
            r->n_peer = s_npeer;
            r->n_cpu = s_ncpu;
        }
        if (pub) {
            __syncthreads();   // s_ne is final
            dm_xring_headers(a, s_ids, s_kind, n, tid, s_nx, s_ne, s_ncpu);
        }
    } else {
        const long long i = (long long) (blockIdx.x - 1) * kDmThreads + tid;
        const long long nv = (long long) a.n_tok * a.n_embd;
        void* xq = plan ? a.xq : a.xq_pub;
        if (tid < kDmThreads && i < nv) {   // n_embd is a multiple of 256: whole warps
            const float xi = a.x[i];
            if (!a.peer_f32 && ((plan && a.xq != nullptr) || (!plan && (npeers > 0 || a.rows) && !a.xh)))
                q8_1_store(xi, (block_q8_1*) xq, i);
            if (pub && (s_ncpu > 0 || (a.peer_f32 && npeers > 0))) a.x_m[i] = xi;
            // the peers' f16 rows: the first eight values of a 16-value group write its pairs (v_j, v_{j+8})
            if (pub && a.xh && (npeers > 0 || a.rows) && (i & 15) < 8)
                ((uint32_t*) a.xh_m)[(i >> 4) * 8 + (i & 7)] =
                    pack_half2(xi, a.x[i + 8]);
        }
        if constexpr (Threads == kDmThreads) {
            if (plan && a.sh_gw != nullptr) {   // the shared expert's gate: this block's 256 products, warps summed in order
                __shared__ float s_gp[kDmThreads / 32];
                float pr = 0.0f;
                if (i < nv) pr = __fmul_rn(a.x[i], __uint_as_float((uint32_t) a.sh_gw[i % a.n_embd] << 16));
                pr = warp_sum(pr);
                if ((tid & 31) == 0) s_gp[tid >> 5] = pr;
                __syncthreads();
                if (tid == 0) {
                    float gs = s_gp[0];
#pragma unroll
                    for (int w = 1; w < kDmThreads / 32; ++w) gs += s_gp[w];
                    a.sh_part[blockIdx.x - 1] = gs;
                }
            }
        }
        if (pub && !a.xh && !a.peer_f32 && (npeers > 0 || a.rows)) {
            __syncthreads();
            // this block's 8 q8_1 blocks (288 bytes) to mapped memory, 16 bytes per thread
            const long long b0 = (long long) (blockIdx.x - 1) * (kDmThreads / 32);
            if (b0 * 32 < nv && tid < 18) {
                const uint4* src = (const uint4*) ((const block_q8_1*) xq + b0);
                uint4* dst = (uint4*) ((block_q8_1*) a.xq_m + b0);
                dst[tid] = src[tid];
            }
        }
    }
    if (!pub) return;
    // system-scope fences only in the last arriving block, not once per block: each publishing block fences GPU scope before arriving
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int arrived = atomicAdd(a.ctr, 1u) + 1u;
        if (arrived == gridDim.x) {
            cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_device);
            *a.ctr = 0u;
            __threadfence_system();
            if (a.stats != nullptr) a.stats[0] = dm_clock();
            // the peer's word: the ring, the tokens and whether it has entries (it fetches nothing otherwise)
            doorbell_store_release(a.peer_seq_m, a.ring | (uint32_t) a.n_tok << 16 | (s_npeer > 0 ? 1u << 28 : 0u) |
                                 (a.rows ? 1u << 29 : 0u) | (a.peer_f32 && s_npeer > 0 ? 1u << 27 : 0u));
            dm_xring_doorbells(a, s_nx);
            *(volatile uint32_t*) a.host_seq_m = a.ring;
            __threadfence_system();
        }
    }
}

__global__ void dm_wait_kernel(const DmPlan* plan, const volatile uint32_t* peer_done, const volatile uint32_t* host_flag,
                               uint32_t ring, unsigned long long* stats, int layer, int trigger, unsigned long long* abort) {
    if ((trigger & 1) != 0) pdl_trigger();
    if (stats != nullptr) {
        stats[1] = dm_clock();
        dm_poll_tiers(plan, peer_done, host_flag, ring, stats, abort);
        pdl_wait();
        dm_stat_record(stats, plan, layer);
        return;
    }
    if (plan->counts[2] > 0 && (trigger & 2) == 0) while (doorbell_load_relaxed(const_cast<const uint32_t*>(peer_done)) < ring) spin_pause();
    if (plan->counts[3] > 0) host_wait([&] { return *host_flag >= ring; }, abort, 6u);
    __threadfence_system();
    pdl_wait();   // started during the down kernel: its rows are complete once this returns
}

// the tests: the work items over given groups, without rings (one launch)
__global__ void __launch_bounds__(kDmThreads) dm_test_kernel(NativeExpertLayout L, const unsigned long long* grp_ptr,
                                                              const int32_t* start, int n_groups, const int32_t* tok,
                                                              const int32_t* dst, const block_q8_1* xq, float* gate,
                                                              float* up, float* out, unsigned int* sync, bool gu2) {
    __shared__ DmShared sm;
    if (threadIdx.x == 0) sm.ng = n_groups;
    for (int i = threadIdx.x; i <= n_groups; i += kDmThreads) {
        sm.start[i] = start[i];
        if (i < n_groups) sm.gptr[i] = grp_ptr[i];
    }
    for (int i = threadIdx.x; i < kDmCap; i += kDmThreads) {
        sm.tok[i] = tok[i];
        sm.dst[i] = dst[i];
    }
    __syncthreads();
    dm_experts_any(sm, xq, L, gate, up, out, sync + 1, blockIdx.x, gridDim.x, gu2);
    if (dm_arrive(sync, gridDim.x, sync + 1, n_groups)) sync[0] = 0u;
}


}  // namespace
}  // namespace basalt::kernels
