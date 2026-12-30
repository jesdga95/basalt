// tests/platform/memory_commit_test.cpp - free RAM against free commit charge (Windows): what a new allocation may take,
// and what ends a load or a request. The readings are injected, so every platform runs them.
#include "basalt/platform/memory.hpp"

#include "memory_test_fixture.hpp"
#include "basalt/platform/clock.hpp"

#include <cstdio>
#include <string>
#include <thread>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace memory_test {
namespace {
using namespace basalt::platform;

constexpr uint64_t kMiB = 1ull << 20;
bool grows(uint64_t) { return true; }       // the OS makes the page file larger
bool refuses(uint64_t) { return false; }    // the commit limit is final

int g_fail = 0;
void check(const char* what, bool ok) {
    std::printf("commit %-78s %s\n", what, ok ? "ok" : "   <-- WRONG");
    g_fail |= !ok;
}

RamLevel guard_level(const RamGuardReading& r, uint64_t below_ms) {
    return ram_level(r.available, r.floor, ram_hard_floor(r.floor), {}, below_ms);
}

// A GPU carve-out beside 44.48 GiB of visible RAM (#3956): the driver charges the model's GPU memory to the commit charge,
// which falls to 428 MiB while 28 GiB of RAM stay free.
void carveout_load() {
    const uint64_t ram = gib(28.0), floor = load_ram_floor(kDefaultRamReserveBytes);
    const uint64_t start = gib(50.0) + 428 * kMiB;
    bool runs = true;
    for (int loaded = 0; loaded <= 50; ++loaded)
        runs = runs && load_stop(commit_limited_memory(ram, start - gib(loaded)), floor, refuses) == LoadStop::None;
    check("50 GiB of GPU memory charged, 28 GiB of RAM free: the load runs to its end", runs);
    check("... also at the second report's 492 MiB",
          load_stop(commit_limited_memory(ram, 492 * kMiB), floor, refuses) == LoadStop::None);
    const HostMemory ready = commit_limited_memory(ram, 428 * kMiB);
    const RamGuardReading g = guard_reading(ready, kDefaultRamReserveBytes, refuses);
    check("... and the RAM guard lets requests run, however long it lasts",
          !g.commit && g.available == ram && guard_level(g, 10 * kRamSustainedMs) == RamLevel::Ok);
    check("... but new host memory gets what the commit charge leaves",
          ready.available == 428 * kMiB && ready.pinnable == 428 * kMiB && ram_usable(ready, 0) == 428 * kMiB &&
              ram_usable(ready, kDefaultRamReserveBytes) == 0);
}

void exhaustion() {
    const uint64_t floor = load_ram_floor(kDefaultRamReserveBytes);
    const HostMemory out = commit_limited_memory(gib(28.0), 10 * kMiB);
    check("10 MiB of commit left and no more to have: the load stops for the commit charge",
          load_stop(out, floor, refuses) == LoadStop::Commit);
    check("... none left at all", load_stop(commit_limited_memory(gib(28.0), 0), floor, refuses) == LoadStop::Commit);
    check("... a page file that still grows: it runs", load_stop(out, floor, grows) == LoadStop::None);
    const RamGuardReading g = guard_reading(out, kDefaultRamReserveBytes, refuses);
    check("... a request stops for it", g.commit && g.available == 10 * kMiB && g.floor == kCommitFloor);
    check("... and with room to grow does not", !guard_reading(out, kDefaultRamReserveBytes, grows).commit);
    check("RAM under 1 GiB with commit to spare: the load stops for the RAM",
          load_stop(commit_limited_memory(gib(0.9), gib(40.0)), floor, refuses) == LoadStop::Ram);
    check("no RAM left at all, commit to spare: the same",
          load_stop(commit_limited_memory(0, gib(40.0)), floor, refuses) == LoadStop::Ram);
    check("both short: the RAM is named", load_stop(commit_limited_memory(gib(0.9), 0), floor, refuses) == LoadStop::Ram);
    check("no reading: nothing stops", load_stop(HostMemory{}, floor, refuses) == LoadStop::None);
    const std::string m = commit_exhausted_message(" while loading");
    check("the message names the commit charge and the page file, not RAM running out",
          m.rfind("commit charge used up while loading", 0) == 0 && m.find("page file larger") != std::string::npos &&
              m.find("RAM ran out") == std::string::npos);
    check("so does the line of a request that waits",
          ram_low_text(10 * kMiB, kCommitFloor, true) == "commit charge used up (10 MiB free, RAM plus page file)");
    check("the RAM's line", ram_low_text(1500 * kMiB, 2048 * kMiB, false) == "RAM low (1500 MiB free < 2048 MiB guard)");
}

// A discrete card, conversations growing in RAM (#3452): new host memory must fit in the commit charge too.
void discrete_card() {
    const HostMemory m = commit_limited_memory(gib(20.0), gib(4.0));
    check("20 GiB of RAM, 4 GiB of commit: sizing and pinning see 4 GiB",
          m.available == gib(4.0) && m.pinnable == gib(4.0) && m.commit_short() &&
              ram_usable(m, kDefaultRamReserveBytes) == gib(2.0) && m.shared_room(true) == gib(4.0));
    const RamGuardReading park = ram_guard_reading(m, kDefaultRamReserveBytes);
    check("... and so does a conversation's park, which knows it is the commit charge",
          park.available == gib(4.0) && park.floor == gib(2.0) && park.commit);
    const HostMemory roomy = commit_limited_memory(gib(20.0), gib(60.0));
    check("commit above the RAM: the RAM alone",
          roomy.available == gib(20.0) && !roomy.commit_short() && !ram_guard_reading(roomy, gib(2.0)).commit &&
              roomy.physical().available == gib(20.0));
    const RamGuardReading low = guard_reading(commit_limited_memory(gib(1.5), gib(60.0)), kDefaultRamReserveBytes, refuses);
    check("RAM below the reserve is still low", !low.commit && guard_level(low, 0) == RamLevel::Low);
    const RamGuardReading critical = guard_reading(commit_limited_memory(gib(0.5), gib(60.0)), kDefaultRamReserveBytes, refuses);
    check("... and critical under the hard floor", guard_level(critical, 0) == RamLevel::Critical);
}

void reserve_floor() {
    check("the load keeps 1 GiB free at the default reserve and above",
          load_ram_floor(kDefaultRamReserveBytes) == kRamHardFloor && load_ram_floor(gib(24.0)) == kRamHardFloor);
    check("... a smaller reserve itself", load_ram_floor(512 * kMiB) == 512 * kMiB);
    check("--ram-reserve-mib 0 stops no load and no request",
          load_ram_floor(0) == 0 && load_stop(commit_limited_memory(gib(0.1), 0), 0, refuses) == LoadStop::None &&
              !guard_reading(commit_limited_memory(gib(0.1), 0), 0, refuses).commit);
}

// Without a commit limit (Linux) a reading is judged as it is: the cgroup's room included.
void no_commit_limit() {
    HostMemory m;
    m.host_available = gib(20.0);
    m.host_pinnable = gib(18.0);
    m.cgroup_available = m.cgroup_limit = gib(3.0);
    m.available = m.pinnable = gib(3.0);
    const HostMemory p = m.physical();
    check("no commit limit: the reading stays whole", p.available == m.available && p.pinnable == m.pinnable &&
          p.host_available == m.host_available && p.host_pinnable == m.host_pinnable &&
          p.cgroup_available == m.cgroup_available && !m.commit_short());
    check("... the load runs in 3 GiB of cgroup room", load_stop(m, kRamHardFloor, refuses) == LoadStop::None);
    m.available = m.cgroup_available = gib(0.5);
    check("... and stops for the RAM at 0.5 GiB", load_stop(m, kRamHardFloor, refuses) == LoadStop::Ram);
    const RamGuardReading a = guard_reading(m, gib(2.0), refuses), b = ram_guard_reading(m, gib(2.0));
    check("... the guard reads what it read", a.available == b.available && a.floor == b.floor && a.cgroup && !a.commit);
    check("this machine commits 64 MiB", can_commit(kCommitFloor));
}

#if !defined(_WIN32)
// The exit code of a process whose watchdog runs with `floor` for 300 ms: 0 when nothing ended it.
int watched_exit(uint64_t floor) {
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        start_memory_watchdog(floor);
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        _exit(0);
    }
    int st = 0;
    if (pid < 0 || waitpid(pid, &st, 0) != pid || !WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}
void watchdog_process() {
    if (available_memory() == 0) return;
    check("the watchdog ends a process whose free RAM is below the floor", watched_exit(~0ull >> 1) == 1);
    check("... and one with the floor 0 runs on", watched_exit(0) == 0);
}
#endif
}  // namespace

int commit_cases() {
    carveout_load();
    exhaustion();
    discrete_card();
    reserve_floor();
    no_commit_limit();
#if !defined(_WIN32)
    watchdog_process();
#endif
    return g_fail;
}
}  // namespace memory_test
