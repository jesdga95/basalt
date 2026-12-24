#pragma once

#include <atomic>

namespace basalt::kernels {

// Per-device SM count cache with lock-free relaxed reads and success-only writes.
// Queries that fail or return a non-positive value return 1 without caching so later calls retry.
template <int N = 64>
struct SmCountCache {
    std::atomic<int> entries[N]{};

    template <typename Query>
    int get(int dev, Query&& query) {
        if (dev < 0) return 1;
        if (dev >= N) {
            int v = 0;
            return query(dev, v) && v > 0 ? v : 1;
        }
        int v = entries[dev].load(std::memory_order_relaxed);
        if (v > 0) return v;
        if (!query(dev, v) || v <= 0) return 1;
        entries[dev].store(v, std::memory_order_relaxed);
        return v;
    }
};

}  // namespace basalt::kernels
