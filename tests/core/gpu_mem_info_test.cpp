// tests/core/gpu_mem_info_test.cpp - an integrated GPU's free memory as a plan may spend it (CPU only: the arithmetic of
// integrated_free_bytes, no GPU, no file).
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

    std::printf("gpu_mem_info_test: %d checks passed\n", checks);
    return 0;
}
