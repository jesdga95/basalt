// include/basalt/core/ram_classes.hpp - the size classes of a RAM tier that spills to the pack file: how a layer whose
// experts differ in size splits its RAM places into a few capacities, and which place or victim a blob takes. Free of
// CUDA so a CPU test can drive it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::core::policy {

/// The most capacities a layer's RAM places come in: a place is reused by any expert that fits it, so fewer classes keep
/// the places interchangeable and more of them pad less. Six capacities keep a six-size pack exact.
inline constexpr int kSpillRamClasses = 6;

/// The at most `max_classes` capacities, ascending, that hold every blob of `sizes` ({bytes, count}) with the least total
/// padding, each blob in the smallest capacity that fits it; the fewest capacities among equals. The largest size is
/// always one of them, also with a count of 0.
std::vector<uint64_t> least_waste_classes(std::vector<std::pair<uint64_t, uint64_t>> sizes, size_t max_classes);

/// A layer's RAM places: slot_caps[i] is the capacity of the i-th held expert's place, then the spare's when it has one.
struct RamClassPlan {
    std::vector<uint64_t> slot_caps;
    uint64_t total_bytes = 0;
};

/// How many places of each capacity `class_caps` (ascending, the last one covers every blob) a layer gets for the experts it
/// holds, `held_bytes`. The places above each capacity cover the held experts that need them, and at least the share of such
/// experts among all those off the cards (`off_gpu_bytes`), so the cache can turn over in every class; a layer with an
/// expert of the widest class (`all_layer_bytes`) keeps a place for it.
std::vector<size_t> compute_ram_class_counts(const std::vector<uint64_t>& class_caps,
                                             const std::vector<uint64_t>& all_layer_bytes,
                                             const std::vector<uint64_t>& off_gpu_bytes,
                                             const std::vector<uint64_t>& held_bytes);

/// The bytes of plan_ram_class_slots' places, whatever the order of `held_bytes`. Each expert held more adds bytes.
uint64_t tiered_class_span_bytes(const std::vector<uint64_t>& class_caps, const std::vector<uint64_t>& all_layer_bytes,
                                 const std::vector<uint64_t>& off_gpu_bytes, const std::vector<uint64_t>& held_bytes,
                                 bool want_spare);

/// The places themselves: the largest held experts take the widest ones, so each fits its own (the places above every
/// capacity are at least as many as the held experts above it). `want_spare` adds a free place of the widest class.
RamClassPlan plan_ram_class_slots(const std::vector<uint64_t>& class_caps, const std::vector<uint64_t>& all_layer_bytes,
                                  const std::vector<uint64_t>& off_gpu_bytes, const std::vector<uint64_t>& held_bytes,
                                  bool want_spare);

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
