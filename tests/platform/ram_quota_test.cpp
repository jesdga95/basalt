// The opt-in RAM budget: unchanged physical readings when disabled, quota-only serving, and a live process guard.
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <sstream>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif

using namespace basalt::platform;
namespace {
constexpr uint64_t GiB = 1ull << 30, MiB = 1ull << 20;
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}
bool wait_level(RamLevel wanted) {
    for (int i = 0; i < 100; ++i) {
        if (ram_guard_level() == wanted) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return false;
}
}
int main() {
    auto parse = [](const std::string& text) {
        std::istringstream in(text);
        return parse_process_ram_status(in);
    };
    check(parse("VmRSS: 8388608 kB\nVmSwap: 0 kB\nHugetlbPages: 16777216 kB\n") == 24 * GiB,
          "explicit huge pages are charged separately");
    check(parse("VmRSS: 8 kB\nVmSwap: 2 kB\n") == 10240, "optional huge page field");
    check(parse("VmRSS: 8 kB\nVmSwap: 0 kB\nHugetlbPages: 0 kB\nAnonHugePages: 8 kB\n") == 8192,
          "transparent huge pages are not double counted");
    for (const std::string bad : {"VmRSS: -1 kB\nVmSwap: 0 kB\n", "VmRSS: 1 MB\nVmSwap: 0 kB\n",
         "VmRSS: 0 kB\nVmRSS: 0 kB\nVmSwap: 0 kB\n", "VmRSS: 1 kB junk\nVmSwap: 0 kB\n",
         "VmRSS: 18446744073709551615 kB\nVmSwap: 0 kB\n", "VmRSS: 1 kB\n",
         "VmRSS: 18014398509481983 kB\nVmSwap: 1 kB\n",
         "VmRSS: 18014398509481983 kB\nVmSwap: 0 kB\nHugetlbPages: 1 kB\n",
         "VmRSS: 1 kB\nVmSwap: 0 kB\nHugetlbPages 1 kB\n",
         "VmRSS: 1 kB\nVmSwap: 0 kB\nHugetlbPages: -1 kB\n",
         "VmRSS: 1 kB\nVmSwap: 0 kB\nHugetlbPages: 0 kB\n HugetlbPages: 0 kB\n"})
        check(!parse(bad), "invalid accounting fails closed");
    check(ram_quota_startup_error(0, {}).empty(), "disabled startup requires no accounting");
    check(ram_quota_startup_error(20 * GiB, 19 * GiB).empty(), "positive headroom allows startup below reserve");
    check(!ram_quota_startup_error(20 * GiB, 20 * GiB).empty(), "exact limit refuses startup with zero reserve");
    check(!ram_quota_startup_error(20 * GiB, 24 * GiB).empty(), "final allocation over limit refuses startup");
    check(ram_quota_startup_error(20 * GiB, {}) != ram_quota_startup_error(20 * GiB, 24 * GiB),
          "unknown accounting has a distinct diagnostic");
    check(ram_quota_startup_error(20 * GiB, 19 * GiB).empty(), "recovered sample allows startup");
    HostMemory host;
    host.available = 5 * GiB; host.pinnable = 4 * GiB;
    HostMemory m = host;
    check(apply_ram_quota(m, true, 0, {}, false) && m.available == host.available &&
          m.pinnable == host.pinnable, "disabled leaves the physical sample unchanged");
    check(!apply_ram_quota(m, false, 0, {}, true), "disabled preserves unknown telemetry");
    m = host;
    check(apply_ram_quota(m, true, 24 * GiB, 22 * GiB, false) &&
          m.available == 2 * GiB && m.pinnable == 2 * GiB, "loading caps physical room by process quota");
    m = host;
    check(apply_ram_quota(m, true, 24 * GiB, 10 * GiB, false) &&
          m.available == host.available && m.pinnable == host.pinnable, "loading respects physical limits");
    // A 31 GiB machine at 30 GiB used because other apps grew; engine usage stays at 20 GiB.
    host.available = host.pinnable = GiB;
    m = host;
    check(apply_ram_quota(m, true, 24 * GiB, 20 * GiB, true) && m.available == 4 * GiB &&
          ram_quota_level(m.available, 2 * GiB) == RamLevel::Ok, "other apps do not stop an engine under quota");
    m.available = m.pinnable = 0;
    check(apply_ram_quota(m, false, 24 * GiB, 20 * GiB, true) && m.available == 4 * GiB,
          "serving needs process accounting, not physical telemetry");
    check(ram_quota_remaining(24 * GiB, 24 * GiB) == 0 &&
          ram_quota_remaining(24 * GiB, 25 * GiB) == 0, "quota saturates at zero without underflow");
    check(ram_quota_remaining(24 * GiB, {}) == 0, "missing accounting fails closed");
    check(ram_quota_level(0, 0) == RamLevel::Critical, "zero reserve cannot disable quota exhaustion");
    check(ram_quota_level(MiB, 2 * GiB) == RamLevel::Low, "low headroom alone does not stop a running request");
    check(ram_quota_level(2 * GiB, 2 * GiB) == RamLevel::Ok, "headroom boundary");
    check(ram_quota_level(MiB, 0) == RamLevel::Ok, "positive quota room with zero reserve admits requests");
    m = host;
    check(apply_ram_quota(m, true, 24 * GiB, {}, true) && m.available == 0,
          "unknown process usage cannot admit unbounded RAM");
    m = host;
    check(apply_ram_quota(m, false, 24 * GiB, 20 * GiB, false) && m.available == 0,
          "loading fails closed when physical room is unknown");
#if !defined(_WIN32)
    void* huge = mmap(nullptr, 2 * MiB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    if (huge == MAP_FAILED) {
        std::printf("SKIP: explicit HugeTLB mapping unavailable (no configured pool)\n");
    } else {
        const auto before = process_ram_bytes();
        auto* pages = static_cast<volatile unsigned char*>(huge);
        for (uint64_t i = 0; i < 2 * MiB; i += 4096) pages[i] = 1;
        const auto during = process_ram_bytes();
        munmap(huge, 2 * MiB);
        const auto after = process_ram_bytes();
        check(before && during && *during >= *before + 2 * MiB, "faulted HugeTLB mapping is charged");
        check(after && during && *during >= *after + 2 * MiB, "unmapped HugeTLB mapping is released");
    }
#else
    std::printf("SKIP: live HugeTLB mapping requires Linux\n");
#endif
    const auto baseline = process_ram_bytes();
    check(baseline && *baseline > 0, "live process accounting is available");
    if (baseline) {
        set_ram_limit(*baseline + 16 * MiB);
        set_ram_reserve(0);
        bool known = false;
        check(ram_budget(&known) <= 16 * MiB && known, "live load planner is capped by quota");
        start_ram_guard(0);
        check(wait_level(RamLevel::Ok), "under-quota process is admitted");
        void* allocation = std::malloc(64 * MiB);
        check(allocation != nullptr, "allocate test RAM");
        if (allocation) {
            ram_guard_pause(true);
            auto* pages = static_cast<volatile unsigned char*>(allocation);
            for (uint64_t off = 0; off < 64 * MiB; off += 4096) pages[off] = 0x5a;
            check(ram_guard_level() == RamLevel::Ok, "sleep pauses quota judgement");
            ram_guard_pause(false);
            check(ram_guard_level() == RamLevel::Critical, "wake immediately rechecks quota");
            check(wait_level(RamLevel::Critical), "process growth to quota stops the guard even with reserve zero");
            const auto grown = process_ram_bytes();
            check(grown && *grown >= *baseline + 32 * MiB, "resident allocations are charged to process usage");
            check(engine_available_memory() == 0, "exhausted quota reports zero room");
            std::free(allocation);
            release_free_heap();
            check(wait_level(RamLevel::Ok), "guard recovers after process memory is released");
        }
    }
    std::printf("ram_quota_test: %s\n", failures ? "FAILED" : "OK");
    // The process-lifetime guard thread is intentionally not stopped by the platform API.
    std::fflush(stdout);
    std::_Exit(failures ? 1 : 0);
}
