// Optional decode copies, sized after the first window has loaded its kernels.
#pragma once

#include "basalt/core/alloc_granule.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace basalt::core::policy {

// A partial round favours layers with more slots in the startup profile. Pack by
// layer so lookup and eviction use the same contiguous ranges as ordinary copies.
template<class Base, class Bytes>
std::vector<int64_t> decode_slots(uint64_t free_b, uint64_t keep, uint64_t padding, int layers, int experts,
                                  Base base, Bytes bytes, std::vector<int64_t>& sizes) {
    sizes.clear();
    if (free_b <= keep || free_b - keep <= padding || layers <= 0) return {};
    const uint64_t budget = free_b - keep;
    std::vector<int> order((size_t) layers);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return base(a) > base(b); });
    std::vector<int64_t> lo((size_t) layers + 1, 0);
    uint64_t used = padding;
    for (;;) {
        const uint64_t before = used;
        for (int l : order) {
            int64_t& count = lo[(size_t) l + 1];
            if (base(l) + count >= experts) continue;
            const uint64_t slot = (bytes(l) + 255) / 256 * 256;
            if (!slot || slot > budget - used || cuda_malloc_bytes(used + slot) > budget) continue;
            used += slot;
            ++count;
        }
        if (used == before) break;
    }
    for (int l = 0; l < layers; ++l) {
        sizes.insert(sizes.end(), (size_t) lo[(size_t) l + 1], (int64_t) bytes(l));
        lo[(size_t) l + 1] += lo[(size_t) l];
    }
    return lo;
}

}  // namespace basalt::core::policy
