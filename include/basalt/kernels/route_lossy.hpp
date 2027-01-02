// include/basalt/kernels/route_lossy.hpp - the opt-in routing changes that trade accuracy for fewer missed experts
// (--route-tail-skip, --route-prior, --route-tail-skip-share, --route-substitution-gap; basalt/model/route_flags.hpp):
// which experts the GPUs hold, the tail skip's rule, and the share and swap changes.
//
// All change the output, so a model applies them to its decode windows only.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define ROUTE_LOSSY_HD __host__ __device__
#else
#define ROUTE_LOSSY_HD
#endif

namespace basalt::kernels {

/// One layer's residency tables, one per GPU tier ([n_expert]: the expert's slot, -1 in RAM, or kInFile on disk).
/// A GPU holds an expert when any table has a slot for it.
struct ResidentTabs {
    static constexpr int kMax = 4;
    static constexpr int32_t kInFile = -2;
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
/// token's tail (`tail[j]`).
ROUTE_LOSSY_HD inline bool route_tail_drop(const int32_t* ids, const uint8_t* tail, int n, int i, bool miss) {
    bool drop = miss;
    for (int j = 0; drop && j < n; ++j)
        if (ids[j] == ids[i] && !tail[j]) drop = false;
    return drop;
}

/// Derive (ram_cap, static_single, static_budget, ssd_scale) for progressive SSD-aware --route-tail-skip R when a
/// fraction `file_frac` in (0, 1] of off-GPU experts sit on disk (kInFile). When file_frac <= 0 (RAM-only),
/// route_tail_skip runs exact rank >= R.
///
/// Built from a single conservative constant (`kHalf = 0.5f`, zero per-model tuning):
/// - Independent expert outputs combine in L2 (E[||dh||^2] ~ sum w_i^2), so Pass 1 bounds both single-expert
///   (`w_i^2 <= ssd_scale * w_R^2`) and cumulative (`sum w_i^2 <= ssd_scale * W_tail2`) dropped SSD energy alongside
///   the flat-token linear caps `w_i <= static_single * W_sum` and `sum w_i <= static_budget * W_sum`, where
///   `ssd_scale = 1 + 0.5 * f`, `static_budget = min(0.5, 0.5 * ssd_scale * tail)`, and
///   `static_single = min(static_budget, (0.5 + tail) / k)`.
/// - RAM tail drops (`rank >= R`) tighten smoothly via `ram_cap = (1 - f)^2 / (R + 1)` and back off after SSD drops
///   (`ssd_used + cum_ram <= static_budget * W_sum` and `ssd_used2 + cum_ram2 <= W_tail2`), shifting KLD budget from
///   fast RAM misses to slow disk misses.
ROUTE_LOSSY_HD inline void route_ssd_tail_params(int rank, int k, float file_frac, float& ram_cap,
                                                 float& static_single, float& static_budget, float& ssd_scale) {
    constexpr float kHalf = 0.5f;
    const float f = file_frac < 0.0f ? 0.0f : (file_frac > 1.0f ? 1.0f : file_frac);
    const float u = 1.0f - f;
    const float tail = (float) (k - rank) / (float) k;
    ram_cap = (u * u) / (float) (rank + 1);
    ssd_scale = 1.0f + kHalf * f;
    static_budget = kHalf * ssd_scale * tail;
    if (static_budget > kHalf) static_budget = kHalf;
    static_single = (kHalf + tail) / (float) k;
    if (static_single > static_budget) static_single = static_budget;
}

/// Sum the k router weights of the token starting at `base` into `wsum`; returns true iff base + k <= n and every weight
/// in the token is finite and non-negative with a positive finite sum.
ROUTE_LOSSY_HD inline bool route_token_weight_sum(const float* w, int base, int k, int n, float& wsum) {
    wsum = 0.0f;
    if (base < 0 || base + k > n) return false;
    bool ok = true;
    for (int j = 0; j < k; ++j) {
        const float wj = w[base + j];
        ok = ok && (wj - wj == 0.0f) && wj >= 0.0f;
        wsum += wj;
    }
    return ok && (wsum > 0.0f) && (wsum - wsum == 0.0f);
}

/// --route-tail-skip: an entry whose expert no GPU holds and that every entry naming that expert is in its token's tail
/// gets id -1 and weight 0; the other weights are kept. n_entries <= 128; rank outside 1..k-1 leaves the window as it is.
/// When `file_frac <= 0` (RAM-only, no disk spill), tail is exactly `rank(i) >= rank` (bit-exact to rank-only skip).
/// When `file_frac > 0` (disk-spilling experts marked ResidentTabs::kInFile in any held table), progressively shifts a unified
/// per-token cumulative weight budget from RAM misses (`rank(i) >= rank`) to slow disk misses (`rank(i) > 0`, lightest
/// first), always keeping rank 0 and capping total dropped weight per token at `budget * wsum`.
/// counts (device, optional): [0] entries, [1] entries no GPU holds, [2] entries dropped (added to).
void route_tail_skip(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k, int rank, int n_expert,
                     unsigned long long* counts, void* stream, float file_frac = 0.0f);

/// The tokens of one route_good_lossy window, and the most routed experts per token it takes.
constexpr int kRouteGoodLossyRows = 32;
constexpr int kRouteGoodLossyMaxK = 16;

/// --route-tail-skip-share (`share`) and --route-substitution-gap (`gap`; 0 = off) over a router's choice: ids and
/// weights [n_tokens][k], picked from `logits` [n_tokens][n_expert] under `gate` (RouterGate: SqrtSoftplus or Sigmoid,
/// `bias` [n_expert] or null), each weight the expert's score over the chosen ones' sum times weight_scale.  Each window
/// of kRouteGoodLossyRows tokens (the last may be shorter) on its own:
///   p, an entry's share: its gate score over the sum of its token's k (a token whose sum is not finite and positive is
///   left as it is, its p 0);
///   share: a token's entries no GPU holds, lightest first (a tie to the later slot), are drop candidates while their p
///   sums to `share` or less;
///   gap: each other entry no GPU holds with finite gate score and biased score (`s + bias`), in slot order, takes the held
///   expert its token does not name with the highest finite biased score `b = s + bias` (then the higher gate score `s`,
///   then the lower id) when that biased score is at most `gap` times the token's summed gate score below the entry's own
///   biased score; its weight becomes `min(s(c*), s_entry)` over the token's sum times `weight_scale`;
///   share: a candidate whose expert no other entry of the window still runs from the CPU gets id -1 and weight 0.
/// The other weights are kept.  orig_ids and orig_p ([n_tokens][k], optional): the ids as given and each entry's p.
/// counts (device, optional; ExpertTier::route_counts): [6] entries, [7] entries no GPU holds, [8] entries dropped,
/// [9] entries swapped (added to).  k <= 16, n_expert <= 512.
void route_good_lossy(const float* logits, const float* bias, const ResidentTabs& held, int n_tokens, int k, int n_expert,
                      int gate, float weight_scale, float share, float gap, int32_t* ids, float* weights,
                      int32_t* orig_ids, float* orig_p, unsigned long long* counts, void* stream);

}  // namespace basalt::kernels
