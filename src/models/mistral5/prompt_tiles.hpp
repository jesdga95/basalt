// The prompt staging plan for a single card with the experts backed by RAM.
#pragma once

#include "basalt/core/alloc_granule.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5::tiles {

constexpr int kMaxChunks = 10;

struct Plan {
    int width = 0;
    int chunks = 0;
    int experts = 0;
    uint64_t extra = 0;
    uint64_t staging = 0;
};

// Prefer few wide chunks. A failed loan changes no slots. Once a loan succeeds,
// its placement must stay fixed until the caller installs the selected plan.
template <class Work, class Extra, class Borrow>
Plan plan(int rows, int target, int minimum, int window, int off, uint64_t slot, uint64_t available,
          Work work, Extra extra, Borrow borrow) {
    for (int n = 1; n <= kMaxChunks; ++n) {
        const int width = std::max(minimum, (target + n - 1) / n);
        const int before = (n - 1) * width;
        if (before + window >= rows || before >= target) break;
        const uint64_t added = extra(n, width);
        const uint64_t scratch = work(width) + added;
        // The banks alternate. Leave padding after each bank for product reads
        // past the last weight. Never evict warm copies to widen a bank.
        for (int size : {64, 32, 16, 8}) {
            if (off <= size + 1) continue;
            const uint64_t staging = core::cuda_malloc_bytes(2ull * (size + 1) * slot + 4096);
            const uint64_t need = scratch + staging;
            if (need <= available || (size <= 16 && borrow(need))) return {width, n, size, added, staging};
        }
    }
    return {};
}

// Spread a long read over the fewest remaining passes, bounding the search.
inline int narrower(int rows, int width, int minimum) {
    int next = width / 2;
    if (width > minimum && rows > width) {
        const int passes = (rows + width - 2) / (width - 1);
        if (passes <= 8) next = std::max(next, (rows + passes - 1) / passes);
    }
    return std::max(minimum, next);
}

inline int bank(int expert, int width) { return (expert / width) & 1; }

}  // namespace basalt::models::mistral5::tiles
