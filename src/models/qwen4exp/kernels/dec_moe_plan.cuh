// src/models/qwen4exp/kernels/dec_moe_plan.cuh - the tier plan: the block width, the clock and wait statistics,
// the group plan and the tiers' doorbells.
// A section of dec_moe.cuh; it stands on the shared expert kernels' device code that dec_moe_prelude.cuh
// brings before it.
#pragma once

#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int kDmThreads = 256;
static_assert(kVerifySegMaxT <= kDmMixMaxT, "a solo window (the mixer split's) fits the recurrence block's rows");
static_assert(kVerifyDmMaxRows * 8 <= kDmCap, "a window of the tail's rows fits its entry tables (8 routed experts a row)");

__device__ __forceinline__ unsigned long long dm_clock() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// DM_WAIT_STATS: one layer's times (S[0] doorbell, S[1] CUDA0's work done, S[2] the peer landed, S[3] every
// tier landed, S[4] the CPU pool landed) into the counters; one thread, after every time is stored
__device__ void dm_stat_record(unsigned long long* S, const DmPlan* plan, int layer) {
    const int np = plan->counts[2], nc = plan->counts[3];
    const unsigned long long tr = S[0], tc = S[1];
    const unsigned long long tp = np > 0 ? S[2] : tr, tl = (np > 0 || nc > 0) ? S[3] : tc;
    if (nc > 0) {
        unsigned long long* c = S + kDmStatCpu + 2 * min(nc, 7);
        c[0] += 1; c[1] += S[4] > tr ? S[4] - tr : 0ull;
    }
    const unsigned long long w = tl > tc ? tl - tc : 0ull;
    unsigned long long* b = S + kDmStatBucket + 8 * min(np, 15);
    const unsigned long long wp = np > 0 && tp > tc ? tp - tc : 0ull, wc = nc > 0 && S[4] > tc ? S[4] - tc : 0ull;
    b[0] += 1; b[1] += w > 0; b[2] += w; b[3] += tp > tr ? tp - tr : 0ull; b[4] += tc > tr ? tc - tr : 0ull;
    b[5] += nc > 0; b[6] += wp; b[7] += wc;
    if (layer >= 0 && layer < kDmStatLayers) {
        unsigned long long* l = S + kDmStatLayer + kDmStatPerLayer * layer;
        l[0] += (unsigned long long) np; l[1] += 1; l[2] += w; l[3] += wc; l[4] += wp;
        l[5] += tc > tr ? tc - tr : 0ull; l[6] += np > 0 && tp > tr ? tp - tr : 0ull; l[7] += np > 0;
    }
}

// ---------------------------------------------------------------- tier plan
// Entry i (i < n) of kind `want`: its group (distinct ids in routing order) and position.  s_* are block arrays.
// Supports kDmCap > kDmThreads (e.g. 512 entries on a 256-thread block) and compact integer types in DmTileShared.
// Writes start[0..ng], and per entry pos[i] (its place in the entry list) for entries of kind `want`, -1 else.
template<class KindT, class FlagT, class IdxT>
__device__ __forceinline__ void dm_group(const int32_t* s_ids, const KindT* s_kind, int n, int want, int tid,
                                         FlagT* s_first, IdxT* s_cnt, IdxT* s_gstart, IdxT* s_gidx,
                                         IdxT* s_pos, int32_t* start, int32_t* s_ng, int32_t* s_ne) {
    constexpr int kPasses = (kDmCap + kDmThreads - 1) / kDmThreads;
    int first_r[kPasses], rank_r[kPasses];
    bool mine_r[kPasses];
#pragma unroll
    for (int u = 0; u < kPasses; ++u) {
        const int i = tid + u * kDmThreads;
        int first = i, rank = 0, cnt = 0;
        const bool mine = i < n && (int) s_kind[i] == want;
        if (mine) {
            const int32_t e = s_ids[i];
            for (int j = 0; j < n; ++j)
                if (s_ids[j] == e && (int) s_kind[j] == want) {
                    if (j < first) first = j;
                    if (j < i) ++rank;
                    ++cnt;
                }
        }
        first_r[u] = first;
        rank_r[u] = rank;
        mine_r[u] = mine;
        if (i < kDmCap) {
            s_first[i] = (FlagT) (mine && first == i ? 1 : 0);
            s_cnt[i] = (IdxT) (mine && first == i ? cnt : 0);
        }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kPasses; ++u) {
        const int i = tid + u * kDmThreads;
        if (mine_r[u] && first_r[u] == i) {
            int gi = 0, es = 0;
            for (int j = 0; j < i; ++j) { gi += (int) s_first[j]; es += (int) s_cnt[j]; }
            s_gidx[i] = (IdxT) gi;
            s_gstart[i] = (IdxT) es;
            start[gi] = es;
        }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kPasses; ++u) {
        const int i = tid + u * kDmThreads;
        if (i < kDmCap) s_pos[i] = (IdxT) (mine_r[u] ? (int) s_gstart[first_r[u]] + rank_r[u] : -1);
    }
    if (tid == 0) {
        int ng = 0, ne = 0;
        for (int j = 0; j < n; ++j) { ng += (int) s_first[j]; ne += (int) s_cnt[j]; }
        start[ng] = ne;
        *s_ng = ng;
        *s_ne = ne;
    }
    __syncthreads();
}

// dm_group's plan from a key array (the id of a device entry, -1 else; padded to a multiple of four) read four
// entries at a time.  Leaves s_pos to the caller (no closing barrier): entry tid's place is s_gstart[first] + rank.
__device__ __forceinline__ void dm_group_keys(const int32_t* s_key, int n, int tid, int32_t* s_first, int32_t* s_cnt,
                                              int32_t* s_gstart, int32_t* s_gidx, int32_t* start, int32_t* s_ng,
                                              int32_t* s_ne, int& first_out, int& rank_out) {
    static_assert(kDmGlueCap % 32 == 0, "the scan divides kDmGlueCap across 32 lanes");
    constexpr int kPerLane = kDmGlueCap / 32;
    int first = tid, rank = 0, cnt = 0;
    const int32_t e = tid < n ? s_key[tid] : -1;
    const bool mine = e >= 0;
    if (mine) {
        const int n4 = (n + 3) & ~3;
#pragma unroll 4
        for (int j = 0; j < n4; j += 4) {
            const int4 k4 = *(const int4*) (s_key + j);
            const bool m0 = k4.x == e, m1 = k4.y == e, m2 = k4.z == e, m3 = k4.w == e;
            first = m3 && j + 3 < first ? j + 3 : first;
            first = m2 && j + 2 < first ? j + 2 : first;
            first = m1 && j + 1 < first ? j + 1 : first;
            first = m0 && j < first ? j : first;
            rank += (m0 && j < tid) + (m1 && j + 1 < tid) + (m2 && j + 2 < tid) + (m3 && j + 3 < tid);
            cnt += (int) m0 + (int) m1 + (int) m2 + (int) m3;
        }
    }
    const bool is_first = mine && first == tid;
    if (tid < kDmGlueCap) {
        s_first[tid] = is_first;
        s_cnt[tid] = is_first ? cnt : 0;
    }
    __syncthreads();
    if (tid < 32) {
        int f[kPerLane], c[kPerLane];
        int sf = 0, sc = 0;
#pragma unroll
        for (int q = 0; q < kPerLane; ++q) {
            f[q] = s_first[kPerLane * tid + q];
            c[q] = s_cnt[kPerLane * tid + q];
            sf += f[q];
            sc += c[q];
        }
        int fi = sf, ci = sc;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int fu = __shfl_up_sync(0xffffffffu, fi, d), cu = __shfl_up_sync(0xffffffffu, ci, d);
            if (tid >= d) { fi += fu; ci += cu; }
        }
        const int ng = __shfl_sync(0xffffffffu, fi, 31), ne = __shfl_sync(0xffffffffu, ci, 31);
        int gi = fi - sf, es = ci - sc;
#pragma unroll
        for (int q = 0; q < kPerLane; ++q) {
            if (f[q]) {
                s_gidx[kPerLane * tid + q] = gi;
                s_gstart[kPerLane * tid + q] = es;
                start[gi] = es;
            }
            gi += f[q];
            es += c[q];
        }
        if (tid == 0) {
            start[ng] = ne;
            *s_ng = ng;
            *s_ne = ne;
        }
    }
    __syncthreads();
    first_out = first;
    rank_out = rank;
}

// The tier of expert e from CUDA0's and the peer's residency rows res0 / res1 (global or shared memory; res1 null: no
// peer) and the further peers' rows: CUDA0, the peer, a further peer (3 + q) or the CPU pool (-1).
__device__ __forceinline__ int dm_tier_rows(const DmRouteArgs& a, const int32_t* res0, const int32_t* res1, int32_t e) {
    if (res0[e] >= 0) return 0;
    if (res1 != nullptr && res1[e] >= 0) return 2;
    for (int q = 0; q < a.n_x; ++q)
        if (a.xres[q][e] >= 0) return 3 + q;
    return -1;
}
__device__ __forceinline__ int dm_tier(const DmRouteArgs& a, int32_t e) { return dm_tier_rows(a, a.res0, a.res1, e); }

// The further peers' ring headers: each holds its own entries as kind 2 and every other GPU's as 0.
__device__ void dm_xring_headers(const DmRouteArgs& a, const int32_t* ids, const int32_t* kind, int n, int tid,
                                 const int32_t* nx, int n_vram, int n_cpu) {
    for (int q = 0; q < a.n_x; ++q) {
        DmRing* r = a.xring_m[q];
        for (int i = tid; i < n; i += kDmThreads) {
            const int32_t kd = kind[i];
            r->ids[i] = ids[i];
            r->kind[i] = kd == 3 + q ? 2 : kd >= 0 ? 0 : -1;
            if (a.weights != nullptr) r->w[i] = a.weights[i];
        }
        if (tid == 0) {
            r->n_tok = a.n_tok;
            r->layer = a.layer;
            r->n_vram = n_vram;
            r->n_peer = nx[q];
            r->n_cpu = n_cpu;
        }
    }
}

__device__ void dm_xring_doorbells(const DmRouteArgs& a, const int32_t* nx) {
    for (int q = 0; q < a.n_x; ++q)
        *(volatile uint32_t*) a.xseq_m[q] = a.ring | (uint32_t) a.n_tok << 16 | (nx[q] > 0 ? 1u << 28 : 0u) |
                                            (a.rows ? 1u << 29 : 0u);
}

// both tiers' words polled together, each one's landing time kept (S[2] the peer, S[4] the CPU pool, S[3] both)
__device__ void dm_poll_tiers(const DmPlan* plan, const volatile uint32_t* peer_done, const volatile uint32_t* host_flag,
                              uint32_t ring, unsigned long long* S) {
    bool pd = plan->counts[2] == 0, cd = plan->counts[3] == 0;
    while (!pd || !cd) {
        if (!pd && *peer_done >= ring) { pd = true; S[2] = dm_clock(); }
        if (!cd && *host_flag >= ring) { cd = true; S[4] = dm_clock(); }
        if (!pd || !cd) __nanosleep(32);
    }
    __threadfence_system();
    S[3] = dm_clock();
}

}  // namespace
}  // namespace basalt::kernels
