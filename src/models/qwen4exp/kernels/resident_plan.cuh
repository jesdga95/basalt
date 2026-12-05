// src/models/qwen4exp/kernels/resident_plan.cuh - one group's plan when every routed expert is resident, as one block
// of kResidentPlanMax threads (resident_plan in verify_kernels.hpp describes the layout); shared by resident_plan's own
// kernel and the router that plans its rows itself (native_router_plan).
#pragma once
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <cstdint>

namespace basalt::kernels {

// one thread per window entry: up to kVerifyMaxT tokens x 10 routed experts (640), so 1024 (a smaller table drops the
// last entries of a long window)
inline constexpr int kResidentPlanMax = 1024;
static_assert(kVerifyMaxT * 10 <= kResidentPlanMax, "resident_plan: one thread per entry");

// `tid` is the thread's index in a block of kResidentPlanMax threads; every thread of the block calls it
__device__ __forceinline__ void resident_plan_block(int tid, const int32_t* __restrict__ ids, int n, int k,
                                                    const int32_t* __restrict__ res, int n_expert,
                                                    const uint8_t* cache_base, const unsigned long long* slot_off,
                                                    long long blob, int32_t* __restrict__ pl, long long capx,
                                                    uint32_t* skip, uint32_t ring, volatile uint32_t* plan_err) {
    __shared__ int32_t s_ids[kResidentPlanMax];
    __shared__ unsigned long long s_ptr[kResidentPlanMax];
    __shared__ int32_t s_first[kResidentPlanMax];
    __shared__ int32_t s_cnt[kResidentPlanMax];
    __shared__ int32_t s_gstart[kResidentPlanMax];
    __shared__ int s_bad;
    if (tid == 0) s_bad = 0;
    __syncthreads();

    int32_t eid = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        const int32_t slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if (slot < 0) {
            atomicOr(&s_bad, 1);
        } else {
            s_ptr[tid] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        }
    }
    __syncthreads();
    if (s_bad) {
        if (tid == 0 && skip != nullptr) *skip = 0;
        if (tid == 0 && skip == nullptr) {   // no host plan to fall back on: an empty plan, and the host is told
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    // s_first: the groups an expert's first entry opens (its entries in groups of at most kGroupMaxEntries)
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
        const bool is_first = (first_j == tid);
        s_first[tid] = is_first ? (count_same + kGroupMaxEntries - 1) / kGroupMaxEntries : 0;
        s_cnt[tid] = is_first ? count_same : 0;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (tid < n && first_j == tid) {
        int grp_idx = 0;
        int ent_start = 0;
        for (int j = 0; j < tid; ++j) {
            grp_idx += s_first[j];
            ent_start += s_cnt[j];
        }
        for (int q = 0; q < s_first[tid]; ++q) {
            ptr[grp_idx + q] = s_ptr[tid];
            start[grp_idx + q] = ent_start + q * kGroupMaxEntries;
        }
        s_gstart[tid] = ent_start;
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_gstart[first_j] + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int groups = 0;
        for (int j = 0; j < n; ++j) groups += s_first[j];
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
