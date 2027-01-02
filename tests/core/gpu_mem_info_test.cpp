// tests/core/gpu_mem_info_test.cpp - spendable memory on integrated and discrete GPUs (CPU-only arithmetic).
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
    // discrete WDDM card: avoid double-subtracting WDDM's fallback reserve and Basalt's reserve, while never
    // planning allocations past WDDM's per-process runtime budget
    const size_t card_total = (size_t) gib(16);
    const size_t rt_free = (size_t) gib(11.66);
    const size_t nvml_free = (size_t) gib(12.31);
    const size_t res_700 = (size_t) 700 << 20;
    const size_t res_128 = (size_t) 128 << 20;
    const size_t res_2048 = (size_t) 2048 << 20;
    // idle card with default 700 MiB reserve: capped at runtime_free - 256 MiB (recovers ~444 MiB without crossing
    // the 256 MiB WDDM stall floor)
    check(paged_free_after_reserve(rt_free, nvml_free, card_total, res_700) == rt_free - kPagedRuntimeFloor,
          "WDDM idle card with 700 MiB reserve keeps 256 MiB runtime floor and recovers the rest");
    const size_t pipe = size_t(280) << 20;
    check(paged_free_after_reserve(rt_free, card_total, card_total, res_700 + pipe) ==
              paged_free_after_reserve(rt_free, card_total, card_total, res_700),
          "releasing a pipe reserve buys no slots when the runtime budget binds");
    // peer card with 0 reserve (128 MiB floor): keeps full 128 MiB below runtime_free so allocations never exceed WDDM budget
    check(paged_free_after_reserve(rt_free, nvml_free, card_total, res_128) == rt_free - res_128,
          "WDDM small reserve stays below runtime_free by that reserve");
    // explicit large reserve: honors user reserve below runtime_free
    check(paged_free_after_reserve(rt_free, nvml_free, card_total, res_2048) == nvml_free - res_2048,
          "WDDM explicit large reserve lowers budget below runtime_free");
    // co-tenant process holding VRAM: nvml_free drops below runtime_free
    const size_t busy_nvml = (size_t) gib(9.0);
    check(paged_free_after_reserve(rt_free, busy_nvml, card_total, res_700) == busy_nvml - res_700,
          "WDDM co-tenant VRAM usage lowers budget via nvml_free - reserve");
    // reserve larger than card free: clamps to 0 without underflow
    check(paged_free_after_reserve(rt_free, (size_t) gib(0.5), card_total, res_700) == 0,
          "WDDM reserve above nvml_free clamps to 0");
    // nvml_free above total: clamped to total before subtracting reserve
    check(paged_free_after_reserve((size_t) gib(20), (size_t) gib(20), card_total, res_700) == card_total - res_700,
          "WDDM nvml_free above total is clamped to total");

    // A process can still back fresh pages when its budget is below the card's reserve.
    constexpr size_t mib = 1u << 20;
    constexpr size_t reserve = 728 * mib;
    check(paged_free_after_reserve(415 * mib, 1180 * mib, card_total, reserve) == 159 * mib,
          "415 MiB runtime permits 100 MiB of fresh pages and at most 159 MiB");
    check(paged_free_after_reserve(321 * mib, 1073 * mib, card_total, reserve) == 65 * mib,
          "321 MiB runtime leaves exactly 65 MiB for fresh pages");
    check(paged_free_after_reserve(255 * mib, 1180 * mib, card_total, reserve) == 0,
          "runtime below the stall floor refuses growth");
    check(paged_free_after_reserve(256 * mib, 1180 * mib, card_total, reserve) == 0,
          "runtime at the stall floor refuses growth");
    check(paged_free_after_reserve(415 * mib, reserve, card_total, reserve) == 0,
          "physical free at the reserve refuses growth");
    check(paged_free_after_reserve(415 * mib, reserve + 1, card_total, reserve) == 1,
          "only the byte above the physical reserve is spendable");

    // A cache cut needs the signed shortfall even when no bytes are available for allocation.
    constexpr size_t device_total = 17074421760, pressure_free = 671125504, pool = 112 * mib;
    const auto room = [](size_t runtime, std::optional<size_t> physical, size_t base, size_t extra = 0) {
        const size_t free_b = effective_free_for_reserve(runtime, device_total, physical, base);
        return (int64_t) free_b - (int64_t) base - (int64_t) extra;
    };
    check(room(kPagedRuntimeFloor, device_total, res_700) == 0, "runtime exactly at the floor");
    check(room(kPagedRuntimeFloor - 1, device_total, res_700) == -1, "one byte below the runtime floor");
    check(room(rt_free, res_700 - 1, res_700) == -1, "one byte below the physical reserve");
    check(room(res_128 - 1, device_total, res_128) == -1, "a small reserve gets no runtime credit");
    check(room(rt_free, 0, res_700) == -(int64_t) res_700, "a physical zero binds even with runtime room");
    check(room(rt_free, std::nullopt, res_700) == (int64_t) (rt_free - res_700),
          "without paging or NVML the full reserve comes out of runtime free");
    check(room(0, std::nullopt, res_700, pool) == -812 * (int64_t) mib,
          "an exhausted runtime gets no credit without NVML");

    check(room(0, pressure_free, 0, res_700 + pool) == -812 * (int64_t) mib,
          "ordinary free loses the reserve overlap at zero runtime free");
    check(room(0, pressure_free, res_700, pool) == -385875968, "pool headroom adds to the runtime deficit");
    check(room(0, pressure_free, res_700 + pipe, pool) == -473919488, "the pipe makes physical free bind");
    check(room(0, device_total, res_700 + pipe, pool) == room(0, device_total, res_700, pool),
          "releasing the pipe buys no room when the runtime binds");
    check(room(455045120, 1162768384, res_700, pool + 64 * mib) == 2060288,
          "regrowth retains pool headroom and the extra cushion");
    check(paged_free_after_reserve(SIZE_MAX - 1, SIZE_MAX, SIZE_MAX, res_700) == SIZE_MAX - res_700,
          "reserve overlap cannot wrap past the physical bound");
    check(paged_free_after_reserve(SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX) == 0,
          "a reserve equal to the entire card leaves no allocation room");

    std::printf("gpu_mem_info_test: %d checks passed\n", checks);
    return 0;
}
