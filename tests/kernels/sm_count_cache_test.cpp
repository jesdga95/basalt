#include "sm_count_cache.hpp"

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

using basalt::kernels::SmCountCache;

bool expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return false;
    }
    return true;
}

bool test_retry_after_failure() {
    SmCountCache<> cache;
    int calls = 0;
    auto query = [&](int dev, int& out) {
        if (dev != 0) return false;
        ++calls;
        if (calls == 1) return false;
        if (calls == 2) {
            out = 0;
            return true;
        }
        if (calls == 3) {
            out = -4;
            return true;
        }
        out = 170;
        return true;
    };

    if (!expect(cache.get(0, query) == 1 && calls == 1, "failed query returns 1 without caching")) return false;
    if (!expect(cache.get(0, query) == 1 && calls == 2, "zero count returns 1 without caching")) return false;
    if (!expect(cache.get(0, query) == 1 && calls == 3, "negative count returns 1 without caching")) return false;
    if (!expect(cache.get(0, query) == 170 && calls == 4, "valid query returns 170 and caches it")) return false;
    if (!expect(cache.get(0, query) == 170 && calls == 4, "cached value skips subsequent query")) return false;
    return true;
}

bool test_static_zero_init() {
    static SmCountCache<> cache;
    int calls = 0;
    auto query = [&](int, int& out) {
        ++calls;
        out = 128;
        return true;
    };
    if (!expect(cache.get(2, query) == 128 && calls == 1, "static cache initializes entry")) return false;
    if (!expect(cache.get(2, query) == 128 && calls == 1, "static cache returns cached entry")) return false;
    return true;
}

bool test_ordinal_bounds() {
    SmCountCache<> cache;
    int calls = 0;
    bool fail_high = true;
    auto query = [&](int dev, int& out) {
        ++calls;
        if (dev == 0) {
            out = 170;
            return true;
        }
        if (dev == 63) {
            out = 170;
            return true;
        }
        if (dev == 64) {
            if (fail_high) return false;
            out = 96;
            return true;
        }
        if (dev == 128) {
            out = 108;
            return true;
        }
        return false;
    };

    if (!expect(cache.get(-1, query) == 1 && calls == 0, "negative ordinal skips query and returns 1")) return false;
    if (!expect(cache.get(0, query) == 170 && calls == 1, "ordinal 0 queries once")) return false;
    if (!expect(cache.get(63, query) == 170 && calls == 2, "ordinal 63 queries once")) return false;
    if (!expect(cache.get(63, query) == 170 && calls == 2, "ordinal 63 caches value")) return false;
    if (!expect(cache.get(64, query) == 1 && calls == 3, "ordinal 64 failed query returns 1")) return false;
    fail_high = false;
    if (!expect(cache.get(64, query) == 96 && calls == 4, "ordinal 64 retries after failure")) return false;
    if (!expect(cache.get(64, query) == 96 && calls == 5, "ordinal 64 does not cache")) return false;
    if (!expect(cache.get(128, query) == 108 && calls == 6, "ordinal 128 queries directly")) return false;
    if (!expect(cache.get(128, query) == 108 && calls == 7, "ordinal 128 does not cache")) return false;
    if (!expect(cache.get(0, query) == 170 && calls == 7, "high ordinals do not alias ordinal 0")) return false;
    return true;
}

bool test_concurrent_first_use() {
    constexpr int kThreads = 16;
    constexpr int kIters = 200;

    for (int iter = 0; iter < kIters; ++iter) {
        SmCountCache<> cache;
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::atomic<int> calls{0};
        std::vector<int> results(kThreads, 0);
        std::vector<std::thread> threads;
        threads.reserve(kThreads);

        auto query = [&](int, int& out) {
            calls.fetch_add(1, std::memory_order_relaxed);
            out = 170;
            return true;
        };

        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t]() {
                ready.fetch_add(1, std::memory_order_relaxed);
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                results[t] = cache.get(0, query);
            });
        }
        while (ready.load(std::memory_order_relaxed) < kThreads) {
            std::this_thread::yield();
        }
        go.store(true, std::memory_order_release);
        for (auto& th : threads) th.join();

        for (int t = 0; t < kThreads; ++t) {
            if (!expect(results[t] == 170, "concurrent first use returned 170")) return false;
        }
        const int before = calls.load(std::memory_order_relaxed);
        if (!expect(before >= 1, "at least one thread queried on first use")) return false;
        if (!expect(cache.get(0, query) == 170 && calls.load(std::memory_order_relaxed) == before,
                    "post-race lookup hits cache without querying")) {
            return false;
        }
    }
    return true;
}

bool test_concurrent_failure_then_recovery() {
    constexpr int kThreads = 16;
    constexpr int kIters = 100;

    for (int iter = 0; iter < kIters; ++iter) {
        SmCountCache<> cache;
        std::atomic<int> ready1{0};
        std::atomic<bool> go1{false};
        std::atomic<int> calls{0};
        std::vector<int> results1(kThreads, 0);
        std::vector<std::thread> phase1;
        phase1.reserve(kThreads);

        auto query = [&](int, int& out) {
            if (calls.fetch_add(1, std::memory_order_relaxed) < 8) return false;
            out = 170;
            return true;
        };

        for (int t = 0; t < kThreads; ++t) {
            phase1.emplace_back([&, t]() {
                ready1.fetch_add(1, std::memory_order_relaxed);
                while (!go1.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                results1[t] = cache.get(0, query);
            });
        }
        while (ready1.load(std::memory_order_relaxed) < kThreads) {
            std::this_thread::yield();
        }
        go1.store(true, std::memory_order_release);
        for (auto& th : phase1) th.join();

        for (int t = 0; t < kThreads; ++t) {
            if (!expect(results1[t] == 1 || results1[t] == 170,
                        "concurrent failure/recovery phase 1 returned 1 or 170")) {
                return false;
            }
        }

        // Phase 2: failing calls have passed; all threads must now observe 170 and leave it cached.
        std::atomic<int> ready2{0};
        std::atomic<bool> go2{false};
        std::vector<int> results2(kThreads, 0);
        std::vector<std::thread> phase2;
        phase2.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            phase2.emplace_back([&, t]() {
                ready2.fetch_add(1, std::memory_order_relaxed);
                while (!go2.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                results2[t] = cache.get(0, query);
            });
        }
        while (ready2.load(std::memory_order_relaxed) < kThreads) {
            std::this_thread::yield();
        }
        go2.store(true, std::memory_order_release);
        for (auto& th : phase2) th.join();

        for (int t = 0; t < kThreads; ++t) {
            if (!expect(results2[t] == 170, "concurrent failure/recovery phase 2 returned 170")) return false;
        }
        const int before = calls.load(std::memory_order_relaxed);
        if (!expect(cache.get(0, query) == 170 && calls.load(std::memory_order_relaxed) == before,
                    "post-recovery lookup hits cache without querying")) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    if (!test_retry_after_failure()) return 1;
    if (!test_static_zero_init()) return 1;
    if (!test_ordinal_bounds()) return 1;
    if (!test_concurrent_first_use()) return 1;
    if (!test_concurrent_failure_then_recovery()) return 1;
    std::printf("sm_count_cache_test: all passed\n");
    return 0;
}
