// src/models/qwen4exp/kernels/resident_plan.cuh - one group's plan when every routed expert is resident, as one block
// of kResidentPlanMax threads (resident_plan in verify_kernels.hpp describes the layout); shared by resident_plan's own
// kernel and the router that plans its rows itself (native_router_plan).
#pragma once
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <cstdint>

namespace basalt::kernels {

// a block of kResidentPlanMax threads plans up to kResidentPlanEntries entries (kVerifyMaxT tokens x top-8): one thread
// an expert scans the window's entries in order, so an expert's entries keep their order and its groups follow the
// order of the experts' first entries
inline constexpr int kResidentPlanMax = 1024;
inline constexpr int kResidentPlanExperts = 1024;   // one thread an expert
static_assert(kVerifyMaxT * 8 <= kResidentPlanEntries, "resident_plan: a window's entries at top-8");

// `tid` is the thread's index in a block of kResidentPlanMax threads; every thread of the block calls it
__device__ __forceinline__ void resident_plan_block(int tid, const int32_t* __restrict__ ids, int n, int k,
                                                    const int32_t* __restrict__ res, int n_expert,
                                                    const uint8_t* cache_base, const unsigned long long* slot_off,
                                                    long long blob, int32_t* __restrict__ pl, long long capx,
                                                    uint32_t* skip, uint32_t ring, volatile uint32_t* plan_err) {
    __shared__ int32_t s_ids[kResidentPlanEntries];
    __shared__ int32_t s_cnt[kResidentPlanExperts];
    __shared__ int32_t s_first[kResidentPlanExperts];
    __shared__ int s_bad;
    if (tid == 0) s_bad = 0;
    __syncthreads();
    for (int j = tid; j < n; j += kResidentPlanMax) {
        const int32_t eid = ids[j];
        s_ids[j] = eid;
        if (eid < 0 || eid >= n_expert || res[eid] < 0) atomicOr(&s_bad, 1);
    }
    __syncthreads();
    if (s_bad || n > kResidentPlanEntries || n_expert > kResidentPlanExperts) {
        if (tid == 0 && skip != nullptr) *skip = 0;
        if (tid == 0 && skip == nullptr) {   // no host plan to fall back on: an empty plan, and the host is told
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    // each expert's entries and its first
    const int e = tid;
    int cnt = 0, first = 1 << 30;
    if (e < n_expert) {
        for (int j = 0; j < n; ++j)
            if (s_ids[j] == e) {
                if (cnt == 0) first = j;
                ++cnt;
            }
        s_cnt[e] = cnt;
        s_first[e] = first;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (e < n_expert && cnt > 0) {
        // the experts whose first entry comes earlier: their groups and entries come first
        int grp_idx = 0, ent_start = 0;
        for (int x = 0; x < n_expert; ++x)
            if (s_cnt[x] > 0 && s_first[x] < first) {
                grp_idx += (s_cnt[x] + kGroupMaxEntries - 1) / kGroupMaxEntries;
                ent_start += s_cnt[x];
            }
        const int32_t slot = res[e];
        const unsigned long long p =
            (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        const int ng = (cnt + kGroupMaxEntries - 1) / kGroupMaxEntries;
        for (int q = 0; q < ng; ++q) {
            ptr[grp_idx + q] = p;
            start[grp_idx + q] = ent_start + q * kGroupMaxEntries;
        }
        int r = 0;
        for (int j = 0; j < n; ++j)
            if (s_ids[j] == e) {
                dst[ent_start + r] = j;
                tok[ent_start + r] = j / k;
                ++r;
            }
    }
    if (tid == 0) {
        int groups = 0;
        for (int x = 0; x < n_expert; ++x) groups += (s_cnt[x] + kGroupMaxEntries - 1) / kGroupMaxEntries;
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}

}  // namespace basalt::kernels
