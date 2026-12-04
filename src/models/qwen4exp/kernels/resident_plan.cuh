// src/models/qwen4exp/kernels/resident_plan.cuh - one group's plan when every routed expert is resident, as one block
// of kResidentPlanMax threads (resident_plan in verify_kernels.hpp describes the layout); shared by resident_plan's own
// kernel and the router that plans its rows itself (native_router_plan).
#pragma once
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <cstdint>

namespace basalt::kernels {

// a block of kResidentPlanMax threads plans up to kResidentPlanEntries entries (kVerifyMaxT tokens x top-8): the
// threads of an expert scan the window's entries in order, so an expert's entries keep their order, and its groups
// follow the order of the experts' first entries (a scan over the entries places them)
inline constexpr int kResidentPlanMax = 1024;
inline constexpr int kResidentPlanExperts = 1024;   // one thread an expert
static_assert(kVerifyMaxT * 8 <= kResidentPlanEntries, "resident_plan: a window's entries at top-8");
static_assert(kResidentPlanEntries <= 2 * kResidentPlanMax, "resident_plan: two entries a thread in the scan");

// `tid` is the thread's index in a block of kResidentPlanMax threads; every thread of the block calls it
__device__ __forceinline__ void resident_plan_block(int tid, const int32_t* __restrict__ ids, int n, int k,
                                                    const int32_t* __restrict__ res, int n_expert,
                                                    const uint8_t* cache_base, const unsigned long long* slot_off,
                                                    long long blob, int32_t* __restrict__ pl, long long capx,
                                                    uint32_t* skip, uint32_t ring, volatile uint32_t* plan_err) {
    __shared__ __align__(16) int32_t s_ids[kResidentPlanEntries];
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
    if (tid < 3 && n + tid < kResidentPlanEntries) s_ids[n + tid] = -1;   // the last 16-byte piece's tail
    __syncthreads();
    if (s_bad || n > kResidentPlanEntries || n_expert > kResidentPlanExperts) {
        if (tid == 0 && skip != nullptr) *skip = 0;
        if (tid == 0 && skip == nullptr) {   // no host plan to fall back on: an empty plan, and the host is told
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    // each expert's entries and its first: TPE threads an expert (adjacent lanes), each scanning its share of the
    // entries in 16-byte pieces; `before` = the expert's entries in the shares ahead of this thread's
    const int tpe = n_expert <= kResidentPlanMax / 4 ? 4 : n_expert <= kResidentPlanMax / 2 ? 2 : 1;
    const int e = tid / tpe, part = tid - e * tpe;
    const int n4 = (n + 3) / 4, j0 = n4 * part / tpe, j1 = n4 * (part + 1) / tpe;
    const int4* ids4 = reinterpret_cast<const int4*>(s_ids);
    int mine = 0, first = 1 << 30;
    if (e < n_expert)
        for (int j = j0; j < j1; ++j) {
            const int4 v = ids4[j];
            if (v.x == e) { first = min(first, 4 * j); ++mine; }
            if (v.y == e) { first = min(first, 4 * j + 1); ++mine; }
            if (v.z == e) { first = min(first, 4 * j + 2); ++mine; }
            if (v.w == e) { first = min(first, 4 * j + 3); ++mine; }
        }
    int before = mine, cnt = mine;
    for (int o = 1; o < tpe; o <<= 1) {   // within the expert's lanes: an inclusive scan, its total and first entry
        const int up = __shfl_up_sync(0xffffffffu, before, o, tpe);
        if (part >= o) before += up;
        cnt += __shfl_xor_sync(0xffffffffu, cnt, o, tpe);
        first = min(first, __shfl_xor_sync(0xffffffffu, first, o, tpe));
    }
    before -= mine;
    if (e < n_expert && part == 0) {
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

    // an expert's first group and first entry: the groups and entries of the experts whose first entry comes earlier,
    // an exclusive scan over the entries (an expert counted at its first entry), two entries a thread
    __shared__ int32_t s_wg[32], s_we[32];
    __shared__ int32_t s_grp[kResidentPlanExperts], s_ent[kResidentPlanExperts];
    __shared__ int s_groups;
    {
        const int lane = tid & 31, warp = tid >> 5;
        int wg[2] = {0, 0}, we[2] = {0, 0}, x[2] = {-1, -1};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = 2 * tid + i;
            if (j < n && s_first[s_ids[j]] == j) {
                x[i] = s_ids[j];
                wg[i] = (s_cnt[x[i]] + kGroupMaxEntries - 1) / kGroupMaxEntries;
                we[i] = s_cnt[x[i]];
            }
        }
        int ig = wg[0] + wg[1], ie = we[0] + we[1];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int vg = __shfl_up_sync(0xffffffffu, ig, o), ve = __shfl_up_sync(0xffffffffu, ie, o);
            if (lane >= o) { ig += vg; ie += ve; }
        }
        if (lane == 31) { s_wg[warp] = ig; s_we[warp] = ie; }
        __syncthreads();
        if (warp == 0) {
            int g = s_wg[lane], en = s_we[lane];
            const int g_in = g, e_in = en;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int vg = __shfl_up_sync(0xffffffffu, g, o), ve = __shfl_up_sync(0xffffffffu, en, o);
                if (lane >= o) { g += vg; en += ve; }
            }
            s_wg[lane] = g - g_in;   // the warps before: exclusive
            s_we[lane] = en - e_in;
            if (lane == 31) s_groups = g;
        }
        __syncthreads();
        int bg = s_wg[warp] + ig - (wg[0] + wg[1]), be = s_we[warp] + ie - (we[0] + we[1]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (x[i] >= 0) { s_grp[x[i]] = bg; s_ent[x[i]] = be; }
            bg += wg[i];
            be += we[i];
        }
        __syncthreads();
    }
    if (e < n_expert && cnt > 0) {
        const int grp_idx = s_grp[e], ent_start = s_ent[e];
        const int32_t slot = res[e];
        const unsigned long long p =
            (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        const int ng = (cnt + kGroupMaxEntries - 1) / kGroupMaxEntries;
        for (int q = part; q < ng; q += tpe) {
            ptr[grp_idx + q] = p;
            start[grp_idx + q] = ent_start + q * kGroupMaxEntries;
        }
        int r = ent_start + before;
        const auto put = [&](int j) { dst[r] = j; tok[r] = j / k; ++r; };
        if (mine > 0)
            for (int j = j0; j < j1; ++j) {
                const int4 v = ids4[j];
                if (v.x == e) put(4 * j);
                if (v.y == e) put(4 * j + 1);
                if (v.z == e) put(4 * j + 2);
                if (v.w == e) put(4 * j + 3);
            }
    }
    if (tid == 0) {
        const int groups = s_groups;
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
