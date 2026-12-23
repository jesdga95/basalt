#include "basalt/core/conversation_memory.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>


using namespace basalt::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
}

int main() {
    for (const char* text : {"", "MemFree: 100 kB\n", "MemAvailable: -1 kB\n",
                            "MemAvailable: +1 kB\n", "MemAvailable: 1 MB\n",
                            "MemAvailable: 1\n", "MemAvailable: 1x kB\n",
                            "MemAvailable: 18446744073709551615 kB\n",
                            "MemAvailable: 18446744073709551616 kB\n",
                            "MemAvailable: 1 kB trailing\n",
                            "MemAvailable: 1 kB\nMemAvailable: 2 kB\n"}) {
        std::istringstream input(text);
        check(!conversation_mem_available(input), "missing/malformed telemetry is unknown");
    }
    std::istringstream normal("MemTotal: 999999 kB\nMemAvailable:    12345 kB\nSwapFree: 777 kB\n");
    check(conversation_mem_available(normal) == 12345ULL * 1024, "only MemAvailable is counted");
    std::istringstream zero("MemAvailable: 0 kB");
    check(conversation_mem_available(zero) == 0, "zero available memory is known");
    std::istringstream broken("MemAvailable: 123 kB\n");
    broken.setstate(std::ios::badbit);
    check(!conversation_mem_available(broken), "I/O failure declines admission");
    check(!conversation_memory_admit({}, 0, 0), "unknown fails closed even with zero floor");
    check(conversation_memory_admit(100, 40, 60), "exact allocation plus floor fits");
    check(!conversation_memory_admit(99, 40, 60), "one byte below required memory rejected");
    check(!conversation_memory_admit(59, 0, 60), "floor subtraction cannot underflow");
    check(conversation_memory_admit(60, 0, 60), "post-capture floor check");
    check(!conversation_memory_admit(100, std::numeric_limits<uint64_t>::max(), 1), "allocation arithmetic cannot overflow");
    check(conversation_memory_admit(std::numeric_limits<uint64_t>::max(),
                                   std::numeric_limits<uint64_t>::max(), 0), "maximal exact bound");
    check(!conversation_memory_admit(std::numeric_limits<uint64_t>::max(),
                                    std::numeric_limits<uint64_t>::max(), 1), "maximal sum overflow rejected");
    // Test the real provider without assuming any particular amount of free RAM.
    const auto available = conversation_available_memory();
    check(!available || conversation_memory_admit(available, 0, 0), "provider returns bytes or unknown");
    // The provider must yield a reading wherever the test runs: an unknown reading disables
    // parking, so a probe dead on this OS fails here rather than silently in a serve run.
    check(available.has_value(), "provider returns a reading on this OS");
    // Admit reads only the bytes it is handed, so the same values decide the same on both OSes.
    // Push this OS's own reading through the park arithmetic at its exact bounds; those bounds
    // checks read the value, so they run only when the provider gave one.
    if (available) {
        const uint64_t live = *available;
        check(conversation_memory_admit(live, live, 0), "a park as large as the reading fits");
        check(!conversation_memory_admit(live, live, 1), "one byte of floor excludes that park");
    }
    constexpr uint64_t avail = 10ull << 30, park = 8ull << 30, floor = 2ull << 30;
    check(conversation_memory_admit(avail, park, floor), "fixed numbers admit park plus floor");
    check(!conversation_memory_admit(avail - 1, park, floor), "the same numbers reject one byte lower");
    {   // the verdict names the check that failed, with the numbers that decided
        constexpr uint64_t MiB = 1ull << 20;
        const Admission none = conversation_admission(true, 4096 * MiB, {}, 100 * MiB, 4096 * MiB);
        check(none.check == AdmitCheck::NoTelemetry && !none &&
              conversation_refusal(none) == "host RAM telemetry unavailable", "no telemetry says so");
        const Admission guard = conversation_admission(false, 4096 * MiB, 3000 * MiB, 100 * MiB, 4096 * MiB);
        check(guard.check == AdmitCheck::BelowGuard &&
              conversation_refusal(guard) == "host free 3000 MiB is below the RAM guard's 4096 MiB floor", "guard below its floor");
        const Admission shortage = conversation_admission(true, 4096 * MiB, 8000 * MiB, 6492 * MiB, 4096 * MiB);
        check(shortage.check == AdmitCheck::Short && shortage.available == 8000 * MiB &&
              conversation_refusal(shortage) == "host free 8000 MiB < required 10588 MiB (need 6492 MiB + floor 4096 MiB)",
              "short of need plus floor names the free RAM and the required");
        Admission commit = shortage;
        commit.commit = true;
        check(conversation_refusal(commit) == "commit charge (RAM plus page file) free 8000 MiB < required 10588 MiB (need "
                                              "6492 MiB + floor 4096 MiB)", "short of commit charge names that, not the RAM");
        check((bool) conversation_admission(true, 4096 * MiB, 10588 * MiB, 6492 * MiB, 4096 * MiB), "exactly enough admits");
        check(!none.may_admit_after_reclaim(UINT64_MAX), "unknown telemetry cannot justify shedding");
        check(!guard.may_admit_after_reclaim(1196 * MiB - 1) && guard.may_admit_after_reclaim(1196 * MiB),
              "shedding must cover capture and its floor even when the guard also refused");
        const Admission higher_guard = conversation_admission(false, 4096 * MiB, 3000 * MiB, 100 * MiB, 1024 * MiB);
        check(!higher_guard.may_admit_after_reclaim(1096 * MiB - 1) && higher_guard.may_admit_after_reclaim(1096 * MiB),
              "shedding must also close a larger guard-floor deficit");
        check(!shortage.may_admit_after_reclaim(2588 * MiB - 1) && shortage.may_admit_after_reclaim(2588 * MiB),
              "an optional capture cannot justify evictions when all eligible bytes together are still short");
        const Admission overflow = conversation_admission(true, 0, UINT64_MAX - 1, UINT64_MAX, 1);
        check(!overflow.may_admit_after_reclaim(UINT64_MAX), "a shedding estimate cannot overflow the memory bound");
    }
    {   // one episode per closed stretch of admission; the total survives it
        RefusalEpisodes e;
        check(e.admitted() == 0, "no episode open, nothing to end");
        check(e.refused() && !e.refused() && !e.refused(), "only the first refusal opens the episode");
        check(e.admitted() == 3 && e.admitted() == 0, "the episode ends with its refusal count, once");
        check(e.refused() && e.total() == 4, "a new episode opens; the total counts all");
    }
    {   // a synthetic verdict counts against the check that decided it; an admitted verdict counts nothing
        ParkFigures pf;
        Admission a;
        a.check = AdmitCheck::NoTelemetry; pf.note(a);
        a.check = AdmitCheck::BelowGuard; pf.note(a);
        a.check = AdmitCheck::Short; pf.note(a); pf.note(a);
        pf.note(Admission{});
        check(pf.refused_no_telemetry == 1 && pf.refused_guard == 1 && pf.refused_short == 2,
              "each verdict counts once against its own check");
        check(pf.not_stored == 0 && pf.yield_short == 0, "the paths that never asked admission stay at zero");
    }
    {   // explicit conversation-cache floor stays intact under a cgroup ceiling even with a larger host reserve
        constexpr uint64_t GiB = 1ull << 30;
        auto mk = [](uint64_t host, uint64_t cg) {
            basalt::platform::HostMemory m;
            m.host_available = m.host_pinnable = host;
            m.cgroup_available = m.cgroup_limit = cg;
            m.available = m.pinnable = cg < host ? cg : host;
            return m;
        };
        const ConversationFloor park_floor = ConversationFloor::combine(
            ConversationFloor::exact(8 * GiB), ConversationFloor::from_reserve(16 * GiB));
        check(park_floor.host == 16 * GiB && park_floor.cgroup == 8 * GiB,
              "min_free=8G + reserve=16G keeps host=16G and cgroup=8G");
        const auto cg_win = conversation_memory_reading(mk(115 * GiB, 72 * GiB), park_floor);
        check(cg_win.available == 72 * GiB && cg_win.floor == 8 * GiB && cg_win.cgroup,
              "container with 115G host / 72G cg / 8G min_free / 16G reserve keeps 8G cgroup floor");
        const auto host_win = conversation_memory_reading(mk(20 * GiB, 72 * GiB), park_floor);
        check(host_win.available == 20 * GiB && host_win.floor == 16 * GiB && !host_win.cgroup,
              "tighter host keeps 16G host floor");
        const auto no_cg = conversation_memory_reading(mk(115 * GiB, ~uint64_t{0}), park_floor);
        check(no_cg.available == 115 * GiB && no_cg.floor == 16 * GiB && !no_cg.cgroup,
              "non-cgroup preserves max(min_free, reserve) host floor");
        const ConversationFloor disk = ConversationFloor::from_reserve(16 * GiB, 1 * GiB);
        const ConversationFloor with_disk_hi = ConversationFloor::combine(park_floor, disk);
        check(with_disk_hi.host == 17 * GiB && with_disk_hi.cgroup == 8 * GiB,
              "disk_floor + min_free=8G keeps host=17G and cgroup=8G");
        const ConversationFloor with_disk_lo = ConversationFloor::combine(
            ConversationFloor::exact(1 * GiB), disk);
        check(with_disk_lo.host == 17 * GiB && with_disk_lo.cgroup == 3 * GiB,
              "disk_floor + min_free=1G keeps host=17G and cgroup=3G");
        const auto exact_only = conversation_memory_reading(mk(115 * GiB, 72 * GiB), ConversationFloor::exact(4 * GiB));
        check(exact_only.available == 72 * GiB && exact_only.floor == 4 * GiB && exact_only.cgroup,
              "explicit min_free without reserve keeps 4G cgroup floor");
    }
    std::printf("conversation_memory_test: %d checks passed\n", checks);
}
