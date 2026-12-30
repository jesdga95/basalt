// include/basalt/core/profile_learning.hpp - learning an expert order between requests.
#pragma once

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace basalt::core {

inline bool profile_save_due(bool enabled, double interval_min,
                             std::chrono::steady_clock::time_point saved_at,
                             std::chrono::steady_clock::time_point now) {
    if (!enabled || interval_min <= 0.0) return false;
    return now - saved_at >= std::chrono::duration<double, std::ratio<60>>(interval_min);
}

// Reorder a layer's startup ranking without changing the bytes of any prefix. In a mixed-rate pack
// a large expert moving ahead of a smaller one could otherwise change the number of slots that fit.
template<class Bytes>
void rank_by_lookups(std::vector<int32_t>& order, const uint64_t* counts, Bytes bytes) {
    std::map<uint64_t, std::vector<size_t>> by_size;
    for (size_t i = 0; i < order.size(); ++i) by_size[bytes(order[i])].push_back(i);
    for (const auto& entry : by_size) {
        const auto& positions = entry.second;
        std::vector<int32_t> experts;
        for (size_t i : positions) experts.push_back(order[i]);
        std::stable_sort(experts.begin(), experts.end(), [counts](int32_t a, int32_t b) { return counts[a] > counts[b]; });
        for (size_t i = 0; i < positions.size(); ++i) order[positions[i]] = experts[i];
    }
}

}  // namespace basalt::core
