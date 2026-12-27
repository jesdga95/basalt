// include/basalt/core/ram_classes.hpp - the size classes of a RAM tier that spills to the pack file: how a layer whose
// experts differ in size splits its RAM places into a few capacities, and which place or victim a blob takes. Free of
// CUDA so a CPU test can drive it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace basalt::core::policy {

/// The most capacities a layer's RAM places come in: a place is reused by any expert that fits it, so fewer classes keep
/// the places interchangeable and more of them pad less.
inline constexpr int kSpillRamClasses = 4;

/// The at most `max_classes` capacities, ascending, that hold every blob of `sizes` ({bytes, count}) with the least total
/// padding, each blob in the smallest capacity that fits it; the fewest capacities among equals. The largest size is
/// always one of them, also with a count of 0.
inline std::vector<uint64_t> least_waste_classes(std::vector<std::pair<uint64_t, uint64_t>> sizes, size_t max_classes) {
    std::sort(sizes.begin(), sizes.end());
    size_t m = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (m > 0 && sizes[m - 1].first == sizes[i].first) sizes[m - 1].second += sizes[i].second;
        else sizes[m++] = sizes[i];
    }
    if (m == 0 || max_classes == 0) return {};
    const size_t K = std::min(max_classes, m);
    std::vector<uint64_t> n(m + 1, 0), b(m + 1, 0);
    for (size_t i = 0; i < m; ++i) {
        n[i + 1] = n[i] + sizes[i].second;
        b[i + 1] = b[i] + sizes[i].first * sizes[i].second;
    }
    const auto waste = [&](size_t i, size_t j) { return sizes[j].first * (n[j + 1] - n[i]) - (b[j + 1] - b[i]); };
    // best[c][j]: the least padding of the sizes [0, j] in c + 1 contiguous runs, the last one starting at from[c][j]
    std::vector<std::vector<uint64_t>> best(K, std::vector<uint64_t>(m, UINT64_MAX));
    std::vector<std::vector<size_t>> from(K, std::vector<size_t>(m, 0));
    for (size_t j = 0; j < m; ++j) best[0][j] = waste(0, j);
    for (size_t c = 1; c < K; ++c)
        for (size_t j = c; j < m; ++j)
            for (size_t i = c; i <= j; ++i) {
                const uint64_t w = best[c - 1][i - 1] + waste(i, j);
                if (w < best[c][j]) {
                    best[c][j] = w;
                    from[c][j] = i;
                }
            }
    size_t c = 0;
    while (best[c][m - 1] != best[K - 1][m - 1]) ++c;
    std::vector<uint64_t> caps(c + 1);
    for (size_t j = m - 1;; --c) {
        caps[c] = sizes[j].first;
        if (c == 0) break;
        j = from[c][j] - 1;
    }
    return caps;
}

/// A layer's RAM places: slot_caps[i] is the capacity of the i-th held expert's place, then the spare's when it has one.
struct RamClassPlan {
    std::vector<uint64_t> slot_caps;
    uint64_t total_bytes = 0;
};

/// How many places of each capacity `class_caps` (ascending, the last one covers every blob) a layer gets for the experts it
/// holds, `held_bytes`. The places above each capacity cover the held experts that need them, and at least the share of such
/// experts among all those off the cards (`off_gpu_bytes`), so the cache can turn over in every class; a layer with an
/// expert of the widest class (`all_layer_bytes`) keeps a place for it.
inline std::vector<size_t> compute_ram_class_counts(const std::vector<uint64_t>& class_caps,
                                                    const std::vector<uint64_t>& all_layer_bytes,
                                                    const std::vector<uint64_t>& off_gpu_bytes,
                                                    const std::vector<uint64_t>& held_bytes) {
    const size_t C = class_caps.size(), k = held_bytes.size();
    std::vector<size_t> cnt(C, 0);
    if (C == 0 || k == 0) return cnt;
    const auto above = [](const std::vector<uint64_t>& v, uint64_t cap) {
        return (size_t) std::count_if(v.begin(), v.end(), [cap](uint64_t x) { return x > cap; });
    };
    std::vector<size_t> need_cum(C + 1, 0);   // [c] the places of class c and wider
    for (size_t c = C - 1; c >= 1; --c) {
        const uint64_t prev = class_caps[c - 1];
        const size_t raw = above(held_bytes, prev), off = off_gpu_bytes.size();
        const size_t dom = off > 0 ? (above(off_gpu_bytes, prev) * k + off - 1) / off : 0;
        need_cum[c] = std::min(k, std::max(raw, dom));
        if (c == C - 1 && above(all_layer_bytes, prev) > 0) need_cum[c] = std::max<size_t>(need_cum[c], 1);
        need_cum[c] = std::max(need_cum[c], need_cum[c + 1]);
        cnt[c] = need_cum[c] - need_cum[c + 1];
    }
    cnt[0] = k - need_cum[1];
    return cnt;
}

/// The bytes of plan_ram_class_slots' places, whatever the order of `held_bytes`. Each expert held more adds bytes.
inline uint64_t tiered_class_span_bytes(const std::vector<uint64_t>& class_caps, const std::vector<uint64_t>& all_layer_bytes,
                                        const std::vector<uint64_t>& off_gpu_bytes, const std::vector<uint64_t>& held_bytes,
                                        bool want_spare) {
    if (class_caps.empty() || held_bytes.empty()) return 0;
    const std::vector<size_t> cnt = compute_ram_class_counts(class_caps, all_layer_bytes, off_gpu_bytes, held_bytes);
    uint64_t sum = want_spare ? class_caps.back() : 0;
    for (size_t c = 0; c < cnt.size(); ++c) sum += (uint64_t) cnt[c] * class_caps[c];
    return sum;
}

/// The places themselves: the largest held experts take the widest ones, so each fits its own (the places above every
/// capacity are at least as many as the held experts above it). `want_spare` adds a free place of the widest class.
inline RamClassPlan plan_ram_class_slots(const std::vector<uint64_t>& class_caps, const std::vector<uint64_t>& all_layer_bytes,
                                         const std::vector<uint64_t>& off_gpu_bytes, const std::vector<uint64_t>& held_bytes,
                                         bool want_spare) {
    RamClassPlan plan;
    if (class_caps.empty() || held_bytes.empty()) return plan;
    const std::vector<size_t> cnt = compute_ram_class_counts(class_caps, all_layer_bytes, off_gpu_bytes, held_bytes);
    std::vector<uint64_t> avail_caps;
    avail_caps.reserve(held_bytes.size());
    for (size_t c = cnt.size(); c-- > 0;) avail_caps.insert(avail_caps.end(), cnt[c], class_caps[c]);
    std::vector<size_t> ord(held_bytes.size());
    std::iota(ord.begin(), ord.end(), (size_t) 0);
    std::stable_sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return held_bytes[x] > held_bytes[y]; });
    plan.slot_caps.assign(held_bytes.size(), 0);
    for (size_t j = 0; j < ord.size(); ++j) plan.slot_caps[ord[j]] = avail_caps[j];
    if (want_spare) plan.slot_caps.push_back(class_caps.back());
    plan.total_bytes = std::accumulate(plan.slot_caps.begin(), plan.slot_caps.end(), (uint64_t) 0);
    return plan;
}

/// The index in `places` of the one with the smallest capacity (`cap_of(place)`) that holds `need_bytes`, the first among
/// equals; places.size() when none does.
template <class CapFn>
inline size_t pick_tightest_place(const std::vector<int32_t>& places, uint64_t need_bytes, CapFn&& cap_of) {
    size_t best = places.size();
    uint64_t best_cap = 0;
    for (size_t i = 0; i < places.size(); ++i) {
        const uint64_t cap = cap_of(places[i]);
        if (cap < need_bytes || (best < places.size() && cap >= best_cap)) continue;
        best = i;
        best_cap = cap;
    }
    return best;
}

/// pick_victim among the pinned experts whose place holds `need_bytes`: the least recently used one not in
/// `busy[0..n_busy)`; the tightest place among equals, so a cold start keeps the wide ones, then the lowest id. -1: none.
template <class CapFn>
inline int pick_fitting_victim(const int32_t* idx, const uint64_t* used, int n_expert, const int* busy, int n_busy,
                               uint64_t need_bytes, CapFn&& cap_of) {
    int best = -1;
    uint64_t best_cap = 0;
    for (int e = 0; e < n_expert; ++e) {
        if (idx[e] < 0) continue;
        const uint64_t cap = cap_of(idx[e]);
        if (cap < need_bytes || std::find(busy, busy + n_busy, e) != busy + n_busy) continue;
        if (best >= 0 && (used[e] != used[best] ? used[e] > used[best] : cap >= best_cap)) continue;
        best = e;
        best_cap = cap;
    }
    return best;
}

}  // namespace basalt::core::policy
