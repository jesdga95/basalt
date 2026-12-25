#pragma once
// The cache on the main card, estimated from the same ranked pairs as the loader.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::models::qwen4exp::generate {

struct ProfileCache {
    // End of each slot in profile order. The planner tries many contexts against this one layout.
    std::vector<uint64_t> ends;

    void reset(const std::vector<int64_t>& blobs) {
        ends.clear();
        ends.reserve(blobs.size());
        uint64_t bytes = 0;
        for (const int64_t blob : blobs) {
            bytes += ((uint64_t) blob + 255) / 256 * 256;
            ends.push_back(bytes);
        }
    }

    struct Fit {
        int64_t slots, full;
        uint64_t bytes;
    };

    Fit fit(uint64_t budget, uint64_t full_budget, int64_t count = -1) const {
        const auto limit = count > 0 && count < (int64_t) ends.size() ? ends.begin() + count : ends.end();
        const auto last = std::upper_bound(ends.begin(), limit, budget);
        const auto full = std::upper_bound(ends.begin(), last, full_budget);
        return {last - ends.begin(), full - ends.begin(), last == ends.begin() ? 0 : *(last - 1)};
    }
};

}   // namespace basalt::models::qwen4exp::generate
