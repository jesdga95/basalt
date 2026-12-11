// include/basalt/kernels/route_lossy.hpp - the opt-in routing changes that trade accuracy for fewer missed experts
// (--route-tail-skip, --route-prior; basalt/model/route_flags.hpp): which experts the GPUs hold, and the tail skip's rule.
//
// Both change the output, so a model applies them to its decode windows only.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define ROUTE_LOSSY_HD __host__ __device__
#else
#define ROUTE_LOSSY_HD
#endif

namespace basalt::kernels {

/// One layer's residency tables, one per GPU tier ([n_expert]: the expert's slot, or -1). A GPU holds an expert
/// when any table has a slot for it.
struct ResidentTabs {
    static constexpr int kMax = 4;
    const int32_t* t[kMax] = {};
    int n = 0;
    void add(const int32_t* tab) { if (tab != nullptr && n < kMax) t[n++] = tab; }
    ROUTE_LOSSY_HD bool held(int32_t e) const {
        bool in = false;
        for (int q = 0; q < n; ++q) in |= t[q][e] >= 0;
        return in;
    }
};

/// The most window entries (tokens x k) one route_tail_skip call takes.
constexpr int kRouteTailSkipMax = 128;

/// The rank (0-based) of entry i by router weight among its token's k entries: the heavier first, a tie to the lower slot.
ROUTE_LOSSY_HD inline int route_weight_rank(const float* w, int i, int k) {
    const float wi = w[i];
    const int base = i - i % k;
    int rank = 0;
    for (int j = 0; j < k; ++j) {
        const float wj = w[base + j];
        rank += wj > wi || (wj == wi && base + j < i);
    }
    return rank;
}

/// Whether entry i is dropped: its expert `miss`es every GPU and every entry of the window naming that expert is in its
/// token's tail (`tail[j]`: rank R or lower).
ROUTE_LOSSY_HD inline bool route_tail_drop(const int32_t* ids, const uint8_t* tail, int n, int i, bool miss) {
    bool drop = miss;
    for (int j = 0; drop && j < n; ++j)
        if (ids[j] == ids[i] && !tail[j]) drop = false;
    return drop;
}

/// --route-tail-skip: an entry whose expert no GPU holds and that every entry naming that expert ranks `rank` or lower by
/// router weight in its token (0-based, of k) gets id -1 and weight 0; the other weights are kept. n_entries <= 128;
/// rank outside 1..k-1 leaves the window as it is.
/// counts (device, optional): [0] entries, [1] entries no GPU holds, [2] entries dropped (added to).
void route_tail_skip(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k, int rank, int n_expert,
                     unsigned long long* counts, void* stream);

/// The most window entries (tokens x k) one route_coprune call takes.
constexpr int kRouteCoPruneMax = 256;

/// Configuration for opt-in core-anchored window-coherent MoE pruning (LuckySpec CoPrune,
/// https://doi.org/10.5281/zenodo.25074813).  k_min == 0 disables pruning.
struct CoPruneSpec {
    int k_min = 0;        ///< unconditional per-token core floor (1..k-1; 0 = off)
    float w_min = 0.0f;   ///< aggregate normalized window utility threshold U(e) in (0, 1]
    int protect = 2;      ///< first and last `protect` layers stay unpruned
};

/// Plain CPU reference of route_coprune: exact same tie-breaking, aggregation order, and per-token L1 renormalization
/// as the CUDA kernel.  Active entries have ids[i] >= 0 (pre-dropped -1 entries stay -1 with weight 0).
/// counts (optional): [0] entries seen, [1] entries newly dropped, [2] distinct active experts before,
/// [3] distinct active experts after (added to).
inline void route_coprune_cpu(int32_t* ids, float* weights, int n_entries, int k, int k_min, float w_min,
                              unsigned long long* counts = nullptr) {
    if (k < 2 || k_min < 1 || k_min >= k || !(w_min > 0.0f && w_min <= 1.0f) || n_entries < 1 ||
        n_entries > kRouteCoPruneMax || (n_entries % k) != 0)
        return;

    int32_t orig_ids[kRouteCoPruneMax];
    float orig_w[kRouteCoPruneMax];
    float tok_sum[kRouteCoPruneMax];
    float wn[kRouteCoPruneMax];
    uint8_t core[kRouteCoPruneMax];
    uint8_t keep[kRouteCoPruneMax];

    for (int i = 0; i < n_entries; ++i) {
        orig_ids[i] = ids[i];
        orig_w[i] = orig_ids[i] >= 0 ? weights[i] : 0.0f;
        core[i] = 0;
        keep[i] = 0;
        wn[i] = 0.0f;
        tok_sum[i] = 0.0f;
    }

    for (int base = 0; base < n_entries; base += k) {
        float sum = 0.0f;
        for (int j = 0; j < k; ++j)
            if (orig_ids[base + j] >= 0) sum += orig_w[base + j];
        for (int j = 0; j < k; ++j) {
            const int i = base + j;
            tok_sum[i] = sum;
            if (orig_ids[i] < 0) continue;
            int rank = 0;
            const float wi = orig_w[i];
            for (int r = 0; r < k; ++r) {
                const int q = base + r;
                if (orig_ids[q] < 0) continue;
                const float wq = orig_w[q];
                if (wq > wi || (wq == wi && q < i)) ++rank;
            }
            core[i] = rank < k_min ? 1 : 0;
            wn[i] = sum > 0.0f ? (wi / sum) : 0.0f;
        }
    }

    unsigned long long n_drop = 0, raw_distinct = 0, kept_distinct = 0;
    for (int i = 0; i < n_entries; ++i) {
        const int32_t e = orig_ids[i];
        if (e < 0) continue;
        int k_entry = core[i];
        if (!k_entry) {
            int core_freq = 0;
            float util = 0.0f;
            for (int j = 0; j < n_entries; ++j) {
                if (orig_ids[j] == e) {
                    core_freq += core[j];
                    util += wn[j];
                }
            }
            k_entry = (core_freq >= 1 || util >= w_min) ? 1 : 0;
        }
        keep[i] = (uint8_t) k_entry;
        bool first = true;
        for (int j = 0; j < i; ++j)
            if (orig_ids[j] == e) { first = false; break; }
        if (first) {
            ++raw_distinct;
            if (k_entry) ++kept_distinct;
        }
        if (!k_entry) ++n_drop;
    }

    for (int base = 0; base < n_entries; base += k) {
        bool dropped_any = false;
        float kept_sum = 0.0f;
        for (int j = 0; j < k; ++j) {
            const int i = base + j;
            if (orig_ids[i] < 0) continue;
            if (keep[i]) kept_sum += orig_w[i];
            else dropped_any = true;
        }
        for (int j = 0; j < k; ++j) {
            const int i = base + j;
            if (orig_ids[i] < 0) continue;
            if (!keep[i]) {
                ids[i] = -1;
                weights[i] = 0.0f;
            } else if (dropped_any) {
                weights[i] = kept_sum > 0.0f ? (orig_w[i] * (tok_sum[i] / kept_sum)) : 0.0f;
            }
        }
    }

    if (counts != nullptr) {
        counts[0] += (unsigned long long) n_entries;
        counts[1] += n_drop;
        counts[2] += raw_distinct;
        counts[3] += kept_distinct;
    }
}

/// --route-coprune: opt-in core-anchored window-coherent MoE pruning (LuckySpec CoPrune,
/// https://doi.org/10.5281/zenodo.25074813).  Every active token keeps at least its top `k_min` experts by router
/// weight; any expert in any token's core is reused for free across the window, and non-core experts survive iff their
/// summed normalized window weight U(e) >= `w_min`.  Dropped entries get id -1 and weight 0; surviving weights in each
/// pruned token are renormalized back to the token's pre-pruning L1 sum.
/// counts (device, optional): [0] entries seen, [1] entries dropped, [2] distinct before, [3] distinct after (added to).
void route_coprune(int32_t* ids, float* weights, int n_entries, int k, int k_min, float w_min,
                   unsigned long long* counts, void* stream);

}  // namespace basalt::kernels
