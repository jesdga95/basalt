// src/core/ram_classes.cpp - the size classes of a RAM tier that spills to the pack file (ram_classes.hpp).
#include "basalt/core/ram_classes.hpp"

#include <algorithm>
#include <numeric>

namespace basalt::core::policy {

std::vector<uint64_t> least_waste_classes(std::vector<std::pair<uint64_t, uint64_t>> sizes, size_t max_classes) {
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

std::vector<size_t> compute_ram_class_counts(const std::vector<uint64_t>& class_caps,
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

uint64_t tiered_class_span_bytes(const std::vector<uint64_t>& class_caps, const std::vector<uint64_t>& all_layer_bytes,
                                 const std::vector<uint64_t>& off_gpu_bytes, const std::vector<uint64_t>& held_bytes,
                                 bool want_spare) {
    if (class_caps.empty() || held_bytes.empty()) return 0;
    const std::vector<size_t> cnt = compute_ram_class_counts(class_caps, all_layer_bytes, off_gpu_bytes, held_bytes);
    uint64_t sum = want_spare ? class_caps.back() : 0;
    for (size_t c = 0; c < cnt.size(); ++c) sum += (uint64_t) cnt[c] * class_caps[c];
    return sum;
}

RamClassPlan plan_ram_class_slots(const std::vector<uint64_t>& class_caps, const std::vector<uint64_t>& all_layer_bytes,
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

}  // namespace basalt::core::policy
