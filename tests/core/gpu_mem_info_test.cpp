// tests/core/gpu_mem_info_test.cpp - an integrated GPU's free memory as a plan may spend it (CPU only: the arithmetic of
// integrated_free_bytes, carveout_integrated_memory, and unified_pool_available, no GPU, no file).
#include "basalt/core/gpu_mem_info.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>


using namespace basalt::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
uint64_t gib(double g) { return (uint64_t) (g * 1073741824.0); }
}

int main() {
    const size_t total = (size_t) gib(119.7);
    // after a large file read: the runtime reports MemFree, the page cache is reclaimable
    check(integrated_free_bytes((size_t) gib(8), total, gib(115)) == (size_t) gib(115), "page cache counts as free");
    // a cgroup limit below MemFree: the room under the limit is the bound, not the runtime's larger reading
    check(integrated_free_bytes((size_t) gib(112), total, gib(96)) == (size_t) gib(96), "a cgroup limit lowers free memory");
    check(integrated_free_bytes((size_t) gib(112), total, gib(1)) == (size_t) gib(1), "a full cgroup leaves little free");
    // never more than the pool's total
    check(integrated_free_bytes((size_t) gib(100), total, gib(200)) == total, "at most the total");
    // no host reading: the runtime's own, at most the total
    check(integrated_free_bytes((size_t) gib(8), total, 0) == (size_t) gib(8), "no host reading keeps the runtime's");
    check(integrated_free_bytes((size_t) gib(200), total, 0) == total, "the runtime's reading at most the total");

    // integrated GPU with a dedicated carve-out and a larger shared runtime segment
    {
        size_t out_f = 0, out_t = 0;
        carveout_integrated_memory((size_t) gib(45.8), (size_t) gib(46), (size_t) gib(6.7), (size_t) gib(8),
                                   gib(40.4), gib(54.7), gib(44.6), out_f, out_t);
        check(out_t == (size_t) gib(46) && out_f == (size_t) gib(44.6),
              "carve-out shared segment spans past NVML and tracks commit headroom");

        // reserved-but-untouched virtual memory lowers commit headroom before runtime_free drops
        carveout_integrated_memory((size_t) gib(45.8), (size_t) gib(46), (size_t) gib(6.7), (size_t) gib(8),
                                   gib(40.4), gib(54.7), gib(20.6), out_f, out_t);
        check(out_f == (size_t) gib(20.6), "untouched virtual-memory commit drop bounds free memory");

        // a large page file cannot push free memory past resident physical capacity (carve-out + host available)
        carveout_integrated_memory((size_t) gib(45.8), (size_t) gib(46), (size_t) gib(2), (size_t) gib(8),
                                   gib(28), gib(54.7), gib(120), out_f, out_t);
        check(out_f == (size_t) gib(30), "physical carve-out plus host available caps a large page file");

        // an unexpanded page file below the carve-out never clamps below the carve-out's own free space
        carveout_integrated_memory((size_t) gib(110), (size_t) gib(110), (size_t) gib(95), (size_t) gib(96),
                                   gib(24), gib(30), gib(30), out_f, out_t);
        check(out_t == (size_t) gib(110) && out_f == (size_t) gib(95),
              "commit floor keeps the carve-out's own free bytes available");

        // zero host available with a valid total leaves only the carve-out's free bytes
        carveout_integrated_memory((size_t) gib(40), (size_t) gib(46), (size_t) gib(6), (size_t) gib(8),
                                   0, gib(54.7), std::nullopt, out_f, out_t);
        check(out_f == (size_t) gib(6), "exhausted host RAM falls back to carve-out free bytes");

        // without host readings or without a shared segment beyond the carve-out, stay inside NVML
        carveout_integrated_memory((size_t) gib(40), (size_t) gib(46), (size_t) gib(6), (size_t) gib(8),
                                   0, 0, gib(40), out_f, out_t);
        check(out_t == (size_t) gib(8) && out_f == (size_t) gib(6), "missing host readings keep the NVML clamp");
        carveout_integrated_memory((size_t) gib(8), (size_t) gib(8), (size_t) gib(6), (size_t) gib(8),
                                   gib(40), gib(54.7), gib(44), out_f, out_t);
        check(out_t == (size_t) gib(8) && out_f == (size_t) gib(6), "no shared segment keeps the NVML clamp");

        // saturation guard on overflowed inputs
        carveout_integrated_memory((size_t) gib(16), (size_t) gib(32), (size_t) gib(8), (size_t) gib(8),
                                   UINT64_MAX - 16, UINT64_MAX - 16, std::nullopt, out_f, out_t);
        check(out_t == (size_t) gib(32) && out_f == (size_t) gib(16), "carve-out addition saturates safely");

        // shared-pool predicate matches carveout_integrated_memory
        check(has_shared_carveout_pool((size_t) gib(46), (size_t) gib(8), gib(40), gib(54)),
              "shared carve-out active with larger runtime segment and host readings");
        check(!has_shared_carveout_pool((size_t) gib(46), (size_t) gib(8), 0, 0),
              "shared carve-out inactive without host readings");
        check(!has_shared_carveout_pool((size_t) gib(8), (size_t) gib(8), gib(40), gib(54)),
              "shared carve-out inactive when runtime fits in carve-out");

        // own_free above own_total is clamped to own_total, and out_total never exceeds own_total + host_total
        carveout_integrated_memory((size_t) gib(40), (size_t) gib(46), (size_t) gib(12), (size_t) gib(8),
                                   gib(10), gib(16), std::nullopt, out_f, out_t);
        check(out_t == (size_t) gib(24) && out_f == (size_t) gib(18),
              "carve-out free clamps to own_total and total caps at own_total plus host_total");

        // combined unified pool includes the carve-out and honours commit headroom floored at own_free
        check(unified_pool_available(gib(40), gib(6), std::nullopt) == gib(46), "unified pool sums host and carve-out");
        check(unified_pool_available(gib(40), gib(6), gib(44)) == gib(44), "unified pool honours lower commit headroom");
        check(unified_pool_available(gib(24), gib(95), gib(30)) == gib(95), "unified pool floors commit at own_free");
        check(unified_pool_available(UINT64_MAX - 16, gib(8), std::nullopt) == UINT64_MAX,
              "unified pool addition saturates safely");

        // host contribution is capped by the shared segment size (runtime_total - own_total), so a drop inside a large
        // carve-out is not masked by surplus host RAM when runtime_free lags behind virtual-memory backing
        const size_t large_rt_total = (size_t) gib(110.45);
        const size_t large_own_total = (size_t) gib(96);
        const size_t shared_cap = large_rt_total - large_own_total;
        carveout_integrated_memory((size_t) gib(109), large_rt_total, (size_t) gib(95), large_own_total, gib(24),
                                   gib(30), gib(120), out_f, out_t);
        check(out_t == large_rt_total && out_f == (size_t) gib(109),
              "large carve-out stays bounded by runtime_free when idle");
        carveout_integrated_memory((size_t) gib(108.02), large_rt_total, (size_t) gib(87), large_own_total, gib(24),
                                   gib(30), gib(120), out_f, out_t);
        check(out_f == (size_t) gib(87) + shared_cap,
              "shared segment cap exposes carve-out drop instead of masking it with extra host RAM");
    }

    std::printf("gpu_mem_info_test: %d checks passed\n", checks);
    return 0;
}
