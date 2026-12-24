// tests/platform/memory_test.cpp - lock_resident on 256 MiB (or what the locked-memory limit allows), the RAM floor, the
// file cache decisions and the read-ahead hint on a mapped file view (CPU only, no GPU, no model; one temp file).
#include "basalt/platform/memory.hpp"
#include "basalt/platform/working_set.hpp"

#include "basalt/platform/file.hpp"

#include "memory_test_fixture.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#include <psapi.h>   // QueryWorkingSetEx
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif


namespace memory_test {

// The file tier's unbuffered choice (true = the file cache keeps its reads, so they stay buffered)
int file_cache_keeps_cases() {
    using basalt::platform::file_cache_keeps;
    struct Case { const char* what; double avail, arena, read; bool keeps; };
    const double experts = 71.7;   // routed experts of a large model
    const Case cases[] = {
        // passing the budget asked for and every shard's bytes (103.7 GiB) goes unbuffered although the experts
        // outside the copy would fit the cache
        {"96 GB, budget 72, all shards' bytes", 83.0, 72.0, 103.7, false},
        {"96 GB, budget 72, before the copy (arena = all experts)", 83.0, experts, 0.0, true},
        {"96 GB, budget 72, copy built (48.94 resident)", 83.0 - 48.94, 0.0, experts - 48.94, true},
        {"96 GB, budget 40, before the copy", 83.0, 40.0, experts - 40.0, true},
        {"96 GB, budget 40, copy built", 83.0 - 40.0, 0.0, experts - 40.0, true},
        // low-RAM machines stay unbuffered
        {"64 GB, budget 40, before the copy", 55.0, 40.0, experts - 40.0, false},
        {"64 GB, budget 40, copy built", 15.0, 0.0, experts - 40.0, false},
        {"32 GB, budget 16, before the copy", 26.0, 16.0, experts - 16.0, false},
        {"32 GB, budget 16, copy built", 10.0, 0.0, experts - 16.0, false},
        {"32 GB, Q2_0 experts (34 GiB), budget 8", 26.0, 8.0, 34.0 - 8.0, false},
        {"nothing available", 0.0, 0.0, 1.0, false},
        {"arena larger than the RAM", 10.0, 20.0, 0.0, true},
    };
    int fail = 0;
    for (const Case& c : cases) {
        const bool got = file_cache_keeps(gib(c.avail), gib(c.arena), gib(c.read));
        std::printf("file_cache_keeps %-58s -> %s%s\n", c.what, got ? "buffered" : "unbuffered",
                    got == c.keeps ? "" : "   <-- WRONG");
        fail |= got != c.keeps;
    }
    return fail;
}
// RAM a pool has claimed is left out of what other sizings read, and never takes a reading below zero
int ram_claim_cases() {
    using namespace basalt::platform;
    int fail = 0;
    auto check = [&](const char* what, bool ok) {
        std::printf("ram claim %s%s\n", what, ok ? "" : "   <-- WRONG");
        fail |= !ok;
    };
    const std::string path = (std::filesystem::temp_directory_path() / "basalt_ram_claim_meminfo").string();
    {
        std::ofstream f(path);
        f << "MemTotal: 33554432 kB\nMemFree: 16777216 kB\nMemAvailable: 16777216 kB\n";
    }
    const std::string none = path + ".none";   // no cgroup limit beside the figures above
    auto read = [&](HostMemory& m) { return host_available_memory(m, path, none, none); };
    HostMemory plain, claimed, over;
    check("reads the figures", read(plain) && plain.available > gib(5));
    set_ram_claim(gib(4));
    check("4 GiB leave what is available and pinnable",
          read(claimed) && claimed.available == plain.available - gib(4) &&
              claimed.pinnable == plain.pinnable - std::min(plain.pinnable, gib(4)));
    check("4 GiB leave what the sizings use",
          ram_usable(claimed, gib(2), true) == ram_usable(plain, gib(2), true) - gib(4) &&
              ram_usable(claimed, gib(2), false) == ram_usable(plain, gib(2), false) - gib(4) &&
              ram_guard_reading(claimed, gib(2)).available == ram_guard_reading(plain, gib(2)).available - gib(4));
    check("no cgroup limit stays none", claimed.cgroup_available == ~uint64_t{0} && claimed.ancestor_available == ~uint64_t{0});
    set_ram_claim(gib(1000));
    check("a claim past the RAM leaves nothing", read(over) && over.available == 0 && over.pinnable == 0);
    set_ram_claim(0);
    check("none changes nothing", read(over) && over.available == plain.available);
    // an OS with a commit limit: the RAM and the commit charge lose the claim too, and used up is not "no limit"
    HostMemory commit = commit_limited_memory(gib(40), gib(30));
    take_ram_claim(commit, gib(20));
    check("a commit-limited reading loses it once in each figure",
          commit.available == gib(10) && commit.commit_available == gib(10) && commit.physical().available == gib(20) && commit.commit_short());
    take_ram_claim(commit, gib(100));
    check("a commit-limited reading used up stays a limit", commit.physical_available == 1 && commit.commit_available == 0);
    std::filesystem::remove(path);
    return fail;
}
// The reserve and the serve guard's decision, on injected MemAvailable readings
int ram_reserve_cases() {
    using namespace basalt::platform;
    int fail = 0;
    auto check = [&](const char* what, double got, double want) {
        const bool ok = got > want - 0.01 && got < want + 0.01;
        std::printf("ram reserve %-60s %8.2f GiB%s\n", what, got, ok ? "" : "   <-- WRONG");
        fail |= !ok;
    };
    const double G = 1073741824.0;
    check("the default reserve", ram_reserve() / G, 2.0);
    set_ram_reserve(gib(3));
    check("--ram-reserve-mib 3072", ram_reserve() / G, 3.0);
    set_ram_reserve(kDefaultRamReserveBytes);
    const uint64_t reserve = ram_reserve();
    struct Case { const char* what; double avail; bool low; };
    const Case cases[] = {
        {"well above the reserve", 20.0, false},
        {"exactly at the reserve", 2.0, false},
        {"just below the reserve", 1.99, true},
        {"unknown (0)", 0.0, false},
    };
    for (const Case& c : cases) {
        const bool got = ram_below_floor(gib(c.avail), reserve);
        std::printf("ram guard %-62s -> %s%s\n", c.what, got ? "stop" : "run", got == c.low ? "" : "   <-- WRONG");
        fail |= got != c.low;
    }
    // A successful reading with no headroom must still reach the hard floor.
    fail |= capped_commit_available(gib(20), gib(4)) != gib(4);
    fail |= capped_commit_available(gib(4), gib(20)) != gib(4);
    for (const auto avail : {capped_commit_available(gib(8), 0), capped_commit_available(0, gib(8))}) {
        const auto level = ram_level(avail, reserve, ram_hard_floor(reserve), {}, 0);
        const bool critical = level == RamLevel::Critical;
        std::printf("ram guard exhausted Windows memory -> %s\n", critical ? "critical" : "not critical   <-- WRONG");
        fail |= !critical;
    }
    // Reclaimable host allocations: small, threshold, large, and zero-byte round-trips.
    for (size_t n : {size_t{0}, size_t{4096}, kReclaimableAllocThreshold, size_t{16} << 20}) {
        auto* buf = static_cast<uint8_t*>(alloc_reclaimable(n));
        if (n == 0) { fail |= buf != nullptr; continue; }
        if (!buf) { fail = 1; continue; }
        buf[0] = 0xA5; buf[n - 1] = 0x5A;
        fail |= buf[0] != 0xA5 || buf[n - 1] != 0x5A;
        free_reclaimable(buf, n);
    }
    return fail;
}
// Host reserve vs cgroup ceiling: --ram-reserve-mib applies to host RAM while a finite cgroup keeps at most the
// default headroom below its own ceiling.
int cgroup_reserve_cases() {
    using namespace basalt::platform;
    int fail = 0;
    auto check = [&](const char* what, bool ok) {
        std::printf("cgroup reserve %-57s -> %s\n", what, ok ? "ok" : "   <-- WRONG");
        fail |= !ok;
    };
    const auto mk = [](double host_a, double host_p, double cg_a) {
        HostMemory m;
        m.host_available = gib(host_a);
        m.host_pinnable = gib(host_p);
        m.cgroup_available = cg_a < 0 ? ~uint64_t{0} : gib(cg_a);
        m.cgroup_limit = m.cgroup_available;
        m.available = m.cgroup_available < m.host_available ? m.cgroup_available : m.host_available;
        m.pinnable = m.cgroup_available < m.host_pinnable ? m.cgroup_available : m.host_pinnable;
        return m;
    };
    // The same 60 GiB of room belongs either to this process's leaf or to a slice shared with siblings.
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("basalt-cgroup-test-" + std::to_string(stamp));
    if (!fs::create_directory(dir)) return 1;
    std::ofstream(dir / "meminfo") << "MemAvailable: 104857600 kB\n";
    for (bool v1 : {false, true}) {
        const auto root = dir / (v1 ? "v1" : "v2");
        const auto parent = (v1 ? root / "memory" : root) / "slice";
        const auto leaf = parent / "service";
        fs::create_directories(leaf);
        std::ofstream(dir / "self") << (v1 ? "5:memory:" : "0::") << "/slice/service\n";
        auto set_limit = [&](const fs::path& group, int limit) {
            std::ofstream(group / (v1 ? "memory.limit_in_bytes" : "memory.max"))
                << (limit ? std::to_string(gib(limit)) : v1 ? "9223372036854771712" : "max");
            std::ofstream(group / (v1 ? "memory.usage_in_bytes" : "memory.current")) << gib(12);
            std::ofstream(group / "memory.stat") << (v1 ? "total_inactive_file 0\n" : "inactive_file 0\nfile_dirty 0\nfile_writeback 0\n");
        };
        auto probe = [&](int ancestor, int own, int usable, int floor, int capacity) {
            set_limit(parent, ancestor);
            set_limit(leaf, own);
            HostMemory m;
            if (!host_available_memory(m, (dir / "meminfo").string(), (dir / "self").string(), root.string())) return false;
            const auto guard = ram_guard_reading(m, gib(32));
            return ram_usable(m, gib(32)) == gib(usable) && ram_usable(m, gib(32), false) == gib(usable) &&
                   guard.floor == gib(floor) && guard.available == gib(usable + floor) &&
                   ram_usable(m.capacity(gib(128)), gib(32)) == gib(capacity);
        };
        check(v1 ? "v1 leaf" : "v2 leaf", probe(0, 72, 58, 2, 70));
        // a pool's claim comes out of whichever limit binds; capacity ignores it as it ignores current usage
        set_ram_claim(gib(4));
        check(v1 ? "v1 leaf, 4 GiB claimed" : "v2 leaf, 4 GiB claimed", probe(0, 72, 54, 2, 70));
        check(v1 ? "v1 ancestor, 4 GiB claimed" : "v2 ancestor, 4 GiB claimed", probe(72, 0, 24, 32, 40));
        set_ram_claim(0);
        check(v1 ? "v1 parent" : "v2 parent", probe(72, 0, 28, 32, 40));
        // The leaf is tighter before the reserve, but the parent binds once the full reserve is deducted.
        check(v1 ? "v1 both" : "v2 both", probe(80, 72, 36, 32, 48));
        // A container namespace can expose only the leaf at the root of its memory controller.
        std::ofstream(dir / "self") << (v1 ? "5:memory:/" : "0::/") << "\n";
        set_limit(v1 ? root / "memory" : root, 72);
        HostMemory m;
        check(v1 ? "v1 namespace root" : "v2 namespace root",
              host_available_memory(m, (dir / "meminfo").string(), (dir / "self").string(), root.string()) &&
                  ram_usable(m, gib(32)) == gib(58));
    }
    fs::remove_all(dir);
    // 128G host / 115G avail / 72G cgroup (0.5G used -> 71.5G avail) / 32G reserve
    {
        const HostMemory m = mk(115.0, 115.0, 71.5);
        check("115G host / 71.5G cg / 32G res: ram_usable == 69.5G", ram_usable(m, gib(32.0), true) == gib(69.5));
        check("115G host / 71.5G cg / 32G res: effective == 2G", effective_ram_reserve(m, gib(32.0), true) == gib(2.0));
        const HostMemory m_ok = mk(115.0, 115.0, 3.5);
        const RamGuardReading g_ok = ram_guard_reading(m_ok, gib(32.0));
        check("guard at 3.5G cg: {3.5G, 2G} and Ok",
              g_ok.available == gib(3.5) && g_ok.floor == gib(2.0) &&
                  ram_level(g_ok.available, g_ok.floor, ram_hard_floor(g_ok.floor), {}, 0) == RamLevel::Ok);
        const RamGuardReading g_low = ram_guard_reading(mk(115.0, 115.0, 1.5), gib(32.0));
        check("guard at 1.5G cg: {1.5G, 2G} and Low",
              g_low.available == gib(1.5) && g_low.floor == gib(2.0) &&
                  ram_level(g_low.available, g_low.floor, ram_hard_floor(g_low.floor), {}, 0) == RamLevel::Low);
        const RamGuardReading g_crit = ram_guard_reading(mk(115.0, 115.0, 0.5), gib(32.0));
        check("guard at 0.5G cg: {0.5G, 2G} and Critical",
              g_crit.available == gib(0.5) && g_crit.floor == gib(2.0) &&
                  ram_level(g_crit.available, g_crit.floor, ram_hard_floor(g_crit.floor), {}, 0) == RamLevel::Critical);
    }
    // reserve 0 / 1G / 2G
    {
        const HostMemory m = mk(115.0, 115.0, 71.5);
        check("cgroup_ram_reserve(0/1G/2G/32G)",
              cgroup_ram_reserve(0) == 0 && cgroup_ram_reserve(gib(1.0)) == gib(1.0) &&
                  cgroup_ram_reserve(gib(2.0)) == gib(2.0) && cgroup_ram_reserve(gib(32.0)) == gib(2.0));
        check("reserve 0: full 71.5G usable", ram_usable(m, 0, true) == gib(71.5));
        check("reserve 1G: 70.5G usable", ram_usable(m, gib(1.0), true) == gib(70.5));
        check("reserve 2G: 69.5G usable", ram_usable(m, gib(2.0), true) == gib(69.5));
    }
    // no cgroup
    {
        const HostMemory m = mk(100.0, 100.0, -1.0);
        const RamGuardReading g = ram_guard_reading(m, gib(32.0));
        check("no cgroup: host minus reserve, guard {100G, 32G}",
              ram_usable(m, gib(32.0), true) == gib(68.0) && effective_ram_reserve(m, gib(32.0), true) == gib(32.0) &&
                  g.available == gib(100.0) && g.floor == gib(32.0));
    }
    // host tighter than cgroup
    {
        const HostMemory m = mk(50.0, 50.0, 71.5);
        const RamGuardReading g = ram_guard_reading(m, gib(32.0));
        check("host tighter: usable 18G, effective 32G, guard {50G, 32G}",
              ram_usable(m, gib(32.0), true) == gib(18.0) && effective_ram_reserve(m, gib(32.0), true) == gib(32.0) &&
                  g.available == gib(50.0) && g.floor == gib(32.0));
    }
    // crossover: cgroup smaller raw, host tighter after reserve
    {
        const HostMemory m = mk(80.0, 80.0, 71.5);
        check("crossover: usable 48G, effective 23.5G",
              ram_usable(m, gib(32.0), true) == gib(48.0) && effective_ram_reserve(m, gib(32.0), true) == gib(23.5));
    }
    // CMA excluded from host_pinnable only
    {
        const HostMemory m = mk(100.0, 80.0, 71.5);
        check("CMA + cgroup: pinned 48G, unpinned 68G",
              ram_usable(m, gib(32.0), true) == gib(48.0) && ram_usable(m, gib(32.0), false) == gib(68.0));
        // usable == 0 on pinned host while unpinned host and cgroup still have headroom
        const HostMemory m0 = mk(25.0, 10.0, 14.0);
        check("CMA usable==0 pinned: effective_ram_reserve == 12G (not 2G)",
              ram_usable(m0, gib(12.0), true) == 0 && effective_ram_reserve(m0, gib(12.0), true) == gib(12.0));
        check("CMA usable>0 unpinned: effective_ram_reserve == 2G",
              ram_usable(m0, gib(12.0), false) == gib(12.0) && effective_ram_reserve(m0, gib(12.0), false) == gib(2.0));
    }
    // extra > 0 (e.g. disk_floor = guard + 1 GiB) and domain reporting
    {
        const RamGuardReading g1 = ram_guard_reading(mk(115.0, 115.0, 3.5), gib(32.0), gib(1.0));
        const RamGuardReading g2 = ram_guard_reading(mk(115.0, 115.0, 2.5), gib(32.0), gib(1.0));
        check("extra 1G: cg_floor 3G, Ok at 3.5G and Low at 2.5G",
              g1.available == gib(3.5) && g1.floor == gib(3.0) && g1.cgroup &&
                  g2.available == gib(2.5) && g2.floor == gib(3.0) && g2.cgroup);
        const RamGuardReading host_win = ram_guard_reading(mk(35.0, 35.0, 30.0), gib(40.0));
        check("host breach reports cgroup == false even when host > cg",
              host_win.available == gib(35.0) && host_win.floor == gib(40.0) && !host_win.cgroup);
        const RamGuardReading sep = ram_guard_reading_for(mk(115.0, 115.0, 72.0), gib(16.0), gib(8.0));
        check("separate floors: 115G host / 72G cg -> cg wins with 8G floor",
              sep.available == gib(72.0) && sep.floor == gib(8.0) && sep.cgroup);
    }
    // critical beats low even when low has a larger raw deficit
    {
        const RamGuardReading cg_crit = ram_guard_reading(mk(20.0, 20.0, 0.5), gib(32.0));
        const RamGuardReading host_crit = ram_guard_reading(mk(0.5, 0.5, 1.5), gib(32.0));
        check("critical beats low: cgroup critical wins over 12G host deficit",
              cg_crit.available == gib(0.5) && cg_crit.floor == gib(2.0));
        check("critical beats low: host critical wins over cgroup low",
              host_crit.available == gib(0.5) && host_crit.floor == gib(32.0));
    }
    // overflow safety in sat_add
    {
        const HostMemory m = mk(115.0, 115.0, 71.5);
        const RamGuardReading ov = ram_guard_reading(m, UINT64_MAX - 10, 20);
        check("sat_add overflow does not wrap host_floor", ov.floor >= gib(2.0));
        const RamGuardReading ov_nocg = ram_guard_reading(mk(100.0, 100.0, -1.0), UINT64_MAX - 10, 20);
        check("sat_add overflow clamps to UINT64_MAX without cgroup", ov_nocg.floor == UINT64_MAX);
    }
    return fail;
}
// The read-ahead seam on a real mapped file view. Whether the OS actually prefetched is not observable portably and
// is not what the seam promises, so what is checked is that every range shape returns without faulting and that the
// mapping's bytes stay exactly as written.
int read_ahead_cases() {
    using namespace basalt::platform;
    int fail = 0;
    const bool on = read_ahead_enabled();
    std::printf("read-ahead %-58s -> %s%s\n", "read_ahead_enabled (both platforms)", on ? "on" : "off",
                on ? "" : "   <-- WRONG");
    fail |= !on;

    const uint64_t bytes = 256ull << 10;   // spans more than one 128 KiB hint window
    std::vector<uint8_t> pattern(bytes);
    for (uint64_t i = 0; i < bytes; ++i) pattern[i] = (uint8_t) (i * 13u + (i >> 8) * 7u);
    const std::string path = (std::filesystem::temp_directory_path() / "basalt_memory_test_view.bin").string();
    {
        std::ofstream f(path, std::ios::binary);
        f.write((const char*) pattern.data(), (std::streamsize) bytes);
        if (!f) {
            std::printf("read-ahead %-58s   <-- cannot write %s\n", "temp file", path.c_str());
            return fail | 1;
        }
    }
    // mapped the way the engine maps its file views: whole file, read-only
    const uint8_t* base = nullptr;
#if defined(_WIN32)
    const std::wstring wpath = basalt::platform::to_wide(path);
    if (!wpath.empty()) {
        HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
            base = (const uint8_t*) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
            // the view holds the section and the file open, so both handles go now
            CloseHandle(m);
            CloseHandle(h);
        }
    }
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        void* view = mmap(nullptr, (size_t) bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (view != MAP_FAILED) base = (const uint8_t*) view;
    }
#endif
    if (base == nullptr) {
        std::printf("read-ahead %-58s   <-- cannot map %s\n", "read-only view", path.c_str());
        std::error_code ec;
        std::filesystem::remove(path, ec);
        return fail | 1;
    }
    auto spots_intact = [&](const char* when) {
        bool ok = true;
        for (const uint64_t off : {(uint64_t) 0, (uint64_t) 1234, bytes / 2, bytes - 1}) ok &= base[off] == pattern[off];
        std::printf("read-ahead %-58s -> %s%s\n", when, ok ? "bytes intact" : "bytes CHANGED", ok ? "" : "   <-- WRONG");
        fail |= !ok;
    };
    spots_intact("view reads back as written, before the hints");
    struct HintCase { const char* what; const void* p; uint64_t n; };
    const HintCase cases[] = {
        {"whole view", base, bytes},
        {"page-unaligned interior range", base + 1234, 8ull << 10},
        {"one-byte range", base + bytes / 2, 1},
        {"range running past the end of the view", base + bytes - 100, 1ull << 20},
        {"null pointer", nullptr, 4096},
        {"zero length", base, 0},
    };
    for (const HintCase& c : cases) {
        // the hint is void and silent: reaching the print at all (no fault) and the identical read-back after the
        // whole sequence are what these cases assert
        advise_willneed(c.p, c.n);
        std::printf("read-ahead %-58s -> returned\n", c.what);
    }
    spots_intact("view reads back as written, after every hint");
#if defined(_WIN32)
    UnmapViewOfFile((void*) base);
#else
    munmap((void*) base, (size_t) bytes);
#endif
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return fail;
}
// drop_mapped_view on a real mapped view: ranges of every shape return, bad ranges are refused, and the bytes read
// back as written after the pages were given up (they are re-read from the file when touched again).
int drop_view_cases() {
    using namespace basalt::platform;
    int fail = 0;
    const uint64_t bytes = 1ull << 20;
    std::vector<uint8_t> pattern(bytes);
    for (uint64_t i = 0; i < bytes; ++i) pattern[i] = (uint8_t) (i * 31u + (i >> 9) * 5u);
    const std::string path = (std::filesystem::temp_directory_path() / "basalt_memory_test_drop.bin").string();
    {
        std::ofstream f(path, std::ios::binary);
        f.write((const char*) pattern.data(), (std::streamsize) bytes);
        if (!f) return 1;
    }
    const uint8_t* base = nullptr;
#if defined(_WIN32)
    const std::wstring wpath = basalt::platform::to_wide(path);
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        base = (const uint8_t*) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(m);
        CloseHandle(h);
    }
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        void* view = mmap(nullptr, (size_t) bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (view != MAP_FAILED) base = (const uint8_t*) view;
    }
#endif
    if (base == nullptr) {
        std::printf("drop view %-58s   <-- cannot map\n", "read-only view");
        std::filesystem::remove(path);
        return 1;
    }
    auto intact = [&]() {
        for (uint64_t i = 0; i < bytes; i += 997) if (base[i] != pattern[i]) return false;
        return base[bytes - 1] == pattern[bytes - 1];
    };
    struct Case { const char* what; uint64_t off, n; bool want; };
    const Case cases[] = {
        {"whole view", 0, bytes, true},
        {"page-unaligned interior range", 1234, 300ull << 10, true},
        {"one byte", bytes / 2, 1, true},
        {"the last byte", bytes - 1, 1, true},
        {"zero length", 5, 0, true},
        {"range past the end of the view", bytes - 100, 200, false},
        {"offset past the end of the view", bytes + 1, 1, false},
        {"wrapping uint64 off + bytes overflow", UINT64_MAX - 10, 20, false},
    };
    for (const Case& c : cases) {
        volatile uint8_t sink = 0;
        for (uint64_t i = 0; i < bytes; i += 4096) sink = (uint8_t) (sink + base[i]);   // pages in, so there is something to give up
        const bool got = drop_mapped_view(base, bytes, c.off, c.n);
        const bool ok = got == c.want && intact();
        std::printf("drop view %-58s -> %s%s\n", c.what, got ? "ok" : "refused", ok ? "" : "   <-- WRONG");
        fail |= !ok;
    }
    const bool null_ok = drop_mapped_view(nullptr, 0, 0, 4096);
    std::printf("drop view %-58s -> %s%s\n", "null base", null_ok ? "ok" : "refused", null_ok ? "" : "   <-- WRONG");
    fail |= !null_ok;
#if defined(_WIN32)
    UnmapViewOfFile((void*) base);
#else
    munmap((void*) base, (size_t) bytes);
#endif
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return fail;
}
// The serve guard with a view handed to it: with a reading within its lead of the floor the guard gives the view's
// pages back (Windows; Linux leaves them to MemAvailable) and they read back as written; once the view is withdrawn
// the guard leaves it alone. The floor is left at 0 afterwards, so the guard thread never reads low again.
int guard_reclaim_cases() {
    using namespace basalt::platform;
    int fail = 0;
    const uint64_t bytes = 64ull << 20;
    std::vector<uint8_t> pattern(bytes);
    for (uint64_t i = 0; i < bytes; ++i) pattern[i] = (uint8_t) (i * 29u + (i >> 10) * 3u);
    const std::string path = (std::filesystem::temp_directory_path() / "basalt_memory_test_guard.bin").string();
    {
        std::ofstream f(path, std::ios::binary);
        f.write((const char*) pattern.data(), (std::streamsize) bytes);
        if (!f) return 1;
    }
    const uint8_t* base = nullptr;
#if defined(_WIN32)
    const std::wstring wpath = basalt::platform::to_wide(path);
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        base = (const uint8_t*) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(m);
        CloseHandle(h);
    }
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        void* view = mmap(nullptr, (size_t) bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (view != MAP_FAILED) base = (const uint8_t*) view;
    }
#endif
    if (base == nullptr) {
        std::printf("guard view %-57s   <-- cannot map\n", "read-only view");
        std::filesystem::remove(path);
        return 1;
    }
    auto touch = [&]() {
        volatile uint8_t sink = 0;
        // A sequential scan can lose its first pages before we measure residency. Visit every page once
        // in a nonsequential order. The odd stride is coprime to the power-of-two page count.
        const uint64_t pages = bytes / 4096;
        for (uint64_t i = 0; i < pages; ++i) sink = (uint8_t) (sink + base[(i * 257 % pages) * 4096]);
    };
    auto intact = [&]() {
        for (uint64_t i = 0; i < bytes; i += 997) if (base[i] != pattern[i]) return false;
        return base[bytes - 1] == pattern[bytes - 1];
    };
    // the share of the view's pages in the process's working set; -1 where it is not measured
    auto resident = [&]() -> double {
#if defined(_WIN32)
        const uint64_t pages = bytes / 4096;
        std::vector<PSAPI_WORKING_SET_EX_INFORMATION> ws(pages);
        for (uint64_t i = 0; i < pages; ++i) ws[i].VirtualAddress = (PVOID) (base + i * 4096);
        if (!QueryWorkingSetEx(GetCurrentProcess(), ws.data(), (DWORD) (pages * sizeof ws[0]))) return 0.0;
        uint64_t in = 0;
        for (const PSAPI_WORKING_SET_EX_INFORMATION& w : ws) in += w.VirtualAttributes.Valid;
        return (double) in / (double) pages;
#else
        return -1.0;
#endif
    };
    // half a GiB under the reading: inside the guard's lead without reading as low; set again on every poll, so the
    // machine's own drift does not carry the reading out of the lead
    auto near_floor = [] {
        const uint64_t a = available_memory();
        return a > (512ull << 20) ? a - (512ull << 20) : 0;
    };
    auto report = [&](const char* what, double share, bool ok) {
        if (share < 0) std::printf("guard view %-57s -> %s%s\n", what, ok ? "ok" : "failed", ok ? "" : "   <-- WRONG");
        else std::printf("guard view %-57s -> %.0f%% resident%s\n", what, share * 100.0, ok ? "" : "   <-- WRONG");
        fail |= !ok;
    };
    const bool measured = resident() >= 0;

    touch();
    const double before = resident();
    report("read, before the guard has it", before, !measured || before > 0.9);

    ram_guard_reclaim_view(base, bytes);
    double given = before;
    for (int i = 0; i < 60; ++i) {
        start_ram_guard(near_floor());
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        given = resident();
        if (measured && given < 0.1) break;
    }
    report("handed to the guard, reading within the lead", given, !measured || given < 0.1);
    report("given back, the bytes read as written", -1.0, intact());

    ram_guard_reclaim_view(nullptr, 0);
    touch();
    for (int i = 0; i < 10; ++i) {
        start_ram_guard(near_floor());
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    const double kept = resident();
    report("withdrawn, read again, reading within the lead", kept, !measured || kept > 0.9);
    start_ram_guard(0);

#if defined(_WIN32)
    UnmapViewOfFile((void*) base);
#else
    munmap((void*) base, (size_t) bytes);
#endif
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return fail;
}
// When the guard gives the mapped view back, on injected readings
int reclaim_due_cases() {
    using namespace basalt::platform;
    int fail = 0;
    const uint64_t floor = gib(6.0), lead = gib(1.0), after = gib(7.0), step = 256ull << 20;
    auto check = [&](const char* what, bool got, bool want) {
        std::printf("reclaim due %-62s %s%s\n", what, got ? "yes" : "no", got == want ? "" : "   <-- WRONG");
        fail |= got != want;
    };
    check("above the lead: no", reclaim_due(floor + lead, floor, lead, 0, 0), false);
    check("within the lead, none given yet: yes", reclaim_due(floor + lead - 1, floor, lead, 0, 0), true);
    check("reading unknown: no", reclaim_due(0, floor, lead, 0, 0), false);
    check("view refilled a chunk, cooldown over: yes", reclaim_due(after - step, floor, lead, after, 250), true);
    check("view refilled a chunk, cooldown running: no", reclaim_due(after - step, floor, lead, after, 249), false);
    check("less than a chunk refilled: no", reclaim_due(after - step + 1, floor, lead, after, 10000), false);
    check("low and nothing refilling: no", reclaim_due(floor + lead - 1, floor, lead, floor + lead - 1, 10000), false);
    check("rose above the lead, fell back a chunk: yes", reclaim_due(floor + lead - 1, floor, lead, gib(9.0), 250), true);
    return fail;
}
// The watchdog's line: the budget flag is named only when the resident copy is big enough for it to shrink.
int exhausted_message_cases() {
    using basalt::platform::ram_exhausted_message;
    int fail = 0;
    const uint64_t margin = gib(4.0);
    struct Case { const char* what; bool resident; double copy_gib; bool names_budget; bool names_mmap; };
    const Case cases[] = {
        {"mapped experts, nothing resident", false, 0.0, false, true},
        {"tiny resident copy", true, 0.008, false, false},
        {"empty resident copy", true, 0.0, false, false},
        {"large resident copy", true, 60.0, true, false},
    };
    for (const Case& c : cases) {
        const std::string m = ram_exhausted_message(gib(1.0), c.resident, gib(c.copy_gib), margin);
        const bool budget = m.find("--resident-budget-gib") != std::string::npos;
        const bool mmap = m.find("--mmap-experts") != std::string::npos;
        const bool ok = budget == c.names_budget && mmap == c.names_mmap && m.find("1024 MiB free") != std::string::npos;
        std::printf("ram message %-56s -> %s%s\n", c.what, m.c_str(), ok ? "" : "   <-- WRONG");
        fail |= !ok;
    }
    return fail;
}
// Without a stall reading: samples every 100 ms through BelowFloorClock into ram_level
int ram_level_sustained_cases() {
    using namespace basalt::platform;
    int fail = 0;
    const uint64_t floor = gib(3.09), hard = kRamHardFloor;
    const MemoryStalls none{false, 0.0, 0.0}, calm{true, 2.0, 0.0}, busy{true, kStallSomePct, 0.0};
    auto check = [&](const char* what, bool ok) {
        std::printf("ram level %-60s -> %s\n", what, ok ? "ok" : "   <-- WRONG");
        fail |= !ok;
    };
    // a run of `ms` of readings at `gib_avail`, then the level of the last sample
    auto run = [&](BelowFloorClock& clk, int64_t& t, double gib_avail, int64_t ms, const MemoryStalls& st) {
        RamLevel lv = RamLevel::Ok;
        for (int64_t end = t + ms; t <= end; t += 100)
            lv = ram_level(gib(gib_avail), floor, hard, st, clk.update(t, ram_below_floor(gib(gib_avail), floor)));
        return lv;
    };
    {
        BelowFloorClock clk;
        int64_t t = 0;
        check("a 3 s dip below the guard stays low", run(clk, t, 3.05, 3000, none) == RamLevel::Low);
        check("back above the guard: ok", run(clk, t, 5.0, 100, none) == RamLevel::Ok);
        check("a 9.9 s dip after it restarts the run, still low", run(clk, t, 3.05, 9900, none) == RamLevel::Low);
    }
    {
        BelowFloorClock clk;
        int64_t t = 0;
        check("below for 9 s: low", run(clk, t, 3.05, 9000, none) == RamLevel::Low);
        check("below for 10 s: critical", run(clk, t, 3.05, 1000, none) == RamLevel::Critical);
        check("RAM back: ok", run(clk, t, 4.0, 100, none) == RamLevel::Ok);
        check("a new dip is low again", run(clk, t, 3.05, 500, none) == RamLevel::Low);
    }
    {
        BelowFloorClock clk;
        int64_t t = 0;
        check("swinging around the guard every 2 s never goes critical", [&] {
            for (int i = 0; i < 20; i++)
                if (run(clk, t, i % 2 ? 3.2 : 3.05, 2000, none) == RamLevel::Critical) return false;
            return true;
        }());
    }
    {
        BelowFloorClock clk;
        int64_t t = 0;
        check("under the hard floor: critical at the first sample", run(clk, t, 0.9, 0, none) == RamLevel::Critical);
    }
    {
        BelowFloorClock clk;
        int64_t t = 0;
        check("stall reading calm: low however long below", run(clk, t, 3.05, 30000, calm) == RamLevel::Low);
        check("stall reading busy: critical at once", run(clk, t, 3.05, 0, busy) == RamLevel::Critical);
    }
    return fail;
}
// The serve guard's level: below the floor a request runs on unless RAM is under the hard floor or the OS stalls on it
int ram_level_cases() {
    using namespace basalt::platform;
    int fail = 0;
    const uint64_t floor = gib(3.09), hard = kRamHardFloor;
    const MemoryStalls calm{true, 2.0, 0.0}, busy{true, kStallSomePct, 0.0}, stalled{true, 5.0, kStallFullPct},
                       none{false, 0.0, 0.0};
    struct Case { const char* what; double avail; MemoryStalls st; RamLevel want; };
    const Case cases[] = {
        {"above the floor", 7.13, calm, RamLevel::Ok},
        {"exactly at the floor", 3.09, calm, RamLevel::Ok},
        {"unknown reading (0)", 0.0, stalled, RamLevel::Ok},
        {"the incident's reading, calm", 3139.0 / 1024, calm, RamLevel::Low},
        {"below the floor, calm", 2.5, calm, RamLevel::Low},
        {"just above the hard floor, calm", 1.01, calm, RamLevel::Low},
        {"under the hard floor, calm", 0.99, calm, RamLevel::Critical},
        {"below the floor, some stalls at the limit", 2.5, busy, RamLevel::Critical},
        {"below the floor, full stalls at the limit", 2.5, stalled, RamLevel::Critical},
        {"above the floor, stalls high", 5.0, stalled, RamLevel::Ok},
        {"below the floor, no stall reading, brief", 2.5, none, RamLevel::Low},
        {"above the floor, no stall reading", 5.0, none, RamLevel::Ok},
    };
    const char* names[] = {"ok", "low", "critical"};
    for (const Case& c : cases) {
        const RamLevel got = ram_level(gib(c.avail), floor, hard, c.st, 0);
        std::printf("ram level %-60s -> %s%s\n", c.what, names[(int) got], got == c.want ? "" : "   <-- WRONG");
        fail |= got != c.want;
    }
    // a hard floor above the guard's own is capped at it
    const bool capped = ram_level(gib(1.5), gib(2.0), gib(4.0), calm, 0) == RamLevel::Critical &&
                        ram_level(gib(2.5), gib(2.0), gib(4.0), calm, 0) == RamLevel::Ok;
    std::printf("ram level %-60s -> %s\n", "hard floor above the guard's", capped ? "capped" : "not capped   <-- WRONG");
    fail |= !capped;
    fail |= ram_level_sustained_cases();
    return fail;
}
// How long a request arriving below the floor waits
// The guard paused (a sleeping engine) judges no reading; unpausing judges a fresh one before it returns.
int guard_pause_cases() {
    using namespace basalt::platform;
    if (available_memory() == 0) {
        std::printf("guard pause: SKIPPED, no available-RAM reading here\n");
        return 0;
    }
    int fail = 0;
    auto check = [&](const char* what, bool ok) {
        std::printf("guard pause %-59s %s\n", what, ok ? "ok" : "   <-- WRONG");
        fail |= !ok;
    };
    RamGuardEpoch epoch;
    const uint64_t before_pause = epoch.sample();
    check("a sample in the current running period is accepted", epoch.accepts(before_pause));
    epoch.set_paused(true);
    const uint64_t during_pause = epoch.sample();
    check("a sample in flight is rejected while paused", !epoch.accepts(before_pause));
    epoch.set_paused(false);
    check("the same in-flight sample is rejected after wake", !epoch.accepts(before_pause));
    check("a sample captured while paused is rejected after wake", !epoch.accepts(during_pause));
    const uint64_t after_wake = epoch.sample();
    epoch.set_paused(false);
    check("a duplicate unpause keeps a fresh sample eligible", epoch.accepts(after_wake));
    start_ram_guard(0);
    ram_guard_pause(true);
    ram_guard_pause(false);
    check("floor 0, unpaused: the level is ok", ram_guard_level() == RamLevel::Ok);
    constexpr uint64_t high_floor = ~0ull >> 1;
    ram_guard_pause(true);
    start_ram_guard(high_floor);   // every reading below the floor
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    uint64_t avail = 0;
    uint64_t sampled_floor = high_floor;
    uint64_t configured_floor = 0;
    const RamLevel paused_level = ram_guard_level(&avail, &sampled_floor);
    ram_guard_level(nullptr, &configured_floor);
    check("paused, readings below the floor: the level stays ok", paused_level == RamLevel::Ok);
    check("... configured floor is high", configured_floor == high_floor);
    check("... sampled floor stays zero", sampled_floor == 0);
    const uint64_t drops = ram_guard_drops();
    ram_guard_pause(false);
    sampled_floor = 0;
    bool sampled_cgroup = true;
    const RamLevel unpaused_level = ram_guard_level(&avail, &sampled_floor, nullptr, &sampled_cgroup);
    check("unpaused below the floor: low at once", unpaused_level != RamLevel::Ok);
    check("... counted as one drop", ram_guard_drops() == drops + 1);
    check("... sampled floor changes to high", sampled_floor == high_floor);
    check("... sampled domain is host when uncontainerized", !sampled_cgroup || sampled_floor <= kDefaultRamReserveBytes);
    start_ram_guard(0);
    ram_guard_pause(true);
    ram_guard_pause(false);
    check("floor 0 again: back to ok", ram_guard_level() == RamLevel::Ok);
    return fail;
}
int admit_wait_cases() {
    using namespace basalt::platform;
    int fail = 0;
    auto check = [&](const char* what, bool got, bool want) {
        std::printf("admit wait %-60s %s%s\n", what, got ? "waits" : "starts", got == want ? "" : "   <-- WRONG");
        fail |= got != want;
    };
    check("RAM ok", ram_admit_waits(RamLevel::Ok, 0), false);
    check("low, just arrived", ram_admit_waits(RamLevel::Low, 0), true);
    check("critical, just arrived", ram_admit_waits(RamLevel::Critical, 0), true);
    check("low, the wait nearly over", ram_admit_waits(RamLevel::Low, kRamAdmitWaitMs - 1), true);
    check("low, the wait over", ram_admit_waits(RamLevel::Low, kRamAdmitWaitMs), false);
    check("critical, the wait over", ram_admit_waits(RamLevel::Critical, kRamAdmitWaitMs), false);
    auto cont = [&](const char* what, bool got, bool want) {
        std::printf("admit wait %-60s %s%s\n", what, got ? "continues, no wait" : "a turn, waits",
                    got == want ? "" : "   <-- WRONG");
        fail |= got != want;
    };
    cont("wrap-up after a thinking budget (19 tokens past live)", ram_continues_live(true, 19), true);
    cont("nothing new past live", ram_continues_live(true, 0), true);
    cont("at the continuation limit", ram_continues_live(true, kRamContinueTokens), true);
    cont("one past the continuation limit", ram_continues_live(true, kRamContinueTokens + 1), false);
    cont("a new turn on the live conversation", ram_continues_live(true, 4000), false);
    cont("few tokens, but not from the live conversation", ram_continues_live(false, 19), false);
    cont("a shorter prompt than live", ram_continues_live(true, -5), false);
    return fail;
}
// The pressure file's avg10 figures
int stall_parse_cases() {
    using namespace basalt::platform;
    int fail = 0;
    const MemoryStalls a = parse_memory_stalls("some avg10=12.34 avg60=1.00 avg300=0.10 total=123\n"
                                               "full avg10=5.60 avg60=0.50 avg300=0.05 total=45\n");
    const MemoryStalls b = parse_memory_stalls("some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n");
    const MemoryStalls c = parse_memory_stalls("");
    const bool ok_a = a.known && a.some > 12.33 && a.some < 12.35 && a.full > 5.59 && a.full < 5.61;
    std::printf("stall parse %-58s -> some %.2f full %.2f%s\n", "both lines", a.some, a.full, ok_a ? "" : "   <-- WRONG");
    std::printf("stall parse %-58s -> %s%s\n", "no full line", b.known ? "known" : "unknown", b.known ? "   <-- WRONG" : "");
    std::printf("stall parse %-58s -> %s%s\n", "empty", c.known ? "known" : "unknown", c.known ? "   <-- WRONG" : "");
    fail |= !ok_a || b.known || c.known;
    const MemoryStalls live = memory_stalls();
    std::printf("stall reading here: %s (some %.2f, full %.2f)\n", live.known ? "known" : "none", live.some, live.full);
    return fail;
}
// The stop's error: the floor it fell under, and the budget flag only when the engine's own growth took the RAM
int stop_message_cases() {
    using namespace basalt::platform;
    int fail = 0;
    const uint64_t floor = 3161ull << 20, hard = kRamHardFloor;
    const MemoryStalls calm{true, 1.0, 0.0}, stalled{true, 75.0, 45.0}, none{};
    struct Case { const char* what; double avail; MemoryStalls st; double others, own; const char* has; bool budget; };
    const Case cases[] = {
        {"under the hard floor, other programs", 900.0 / 1024, calm, 2.0, 0.1, "900 MiB free < 1024 MiB hard floor", false},
        {"stalls, other programs", 2.5, stalled, 3.0, 0.5, "and the system stalls on memory (some 75%, full 45%)", false},
        {"no stall reading, the engine grew", 3139.0 / 1024, none, 0.5, 1.5, "RAM low (3139 MiB free < 3161 MiB guard)", true},
        {"other programs' share named", 0.9, calm, 2.0, 0.1, "other programs took 2048 MiB", false},
        {"engine grew 222 MiB of a 1399 MiB drop", 0.9, calm, 1177.0 / 1024, 222.0 / 1024, "other programs took 1177 MiB", false},
        {"engine grew 600 MiB of an 800 MiB drop", 0.9, calm, 200.0 / 1024, 600.0 / 1024, "lower --resident-budget-gib", true},
        {"nothing measured", 0.9, calm, 0.0, 0.0, "request stopped", false},
    };
    for (const Case& c : cases) {
        const std::string m = ram_stop_message(gib(c.avail), floor, hard, c.st, gib(c.others), gib(c.own));
        const bool budget = m.find("--resident-budget-gib") != std::string::npos;
        const bool ok = m.find(c.has) != std::string::npos && budget == c.budget;
        std::printf("ram stop %-50s -> %s%s\n", c.what, m.c_str(), ok ? "" : "   <-- WRONG");
        fail |= !ok;
    }
    // Small explicit reserve (--ram-reserve-mib 1024): hard floor scales to floor / 2 (512 MiB) so Low -> Critical
    // keeps a grace window and stop messages distinguish the guard from the scaled hard floor.
    {
        const uint64_t f0 = 0, f512 = 512ull << 20, f1024 = 1024ull << 20, f2048 = 2048ull << 20, f3072 = 3072ull << 20;
        const bool scales = ram_hard_floor(f0) == 0 && ram_hard_floor(f512) == (256ull << 20) &&
                            ram_hard_floor(f1024) == (512ull << 20) && ram_hard_floor(f2048) == kRamHardFloor &&
                            ram_hard_floor(f3072) == kRamHardFloor;
        std::printf("ram hard floor scaling                                      -> %s\n", scales ? "ok" : "   <-- WRONG");
        fail |= !scales;

        const uint64_t small_hard = ram_hard_floor(f1024);
        const bool grace_ok =
            ram_level(700ull << 20, f1024, small_hard, none, 0) == RamLevel::Low &&
            ram_level(700ull << 20, f1024, small_hard, calm, 30000) == RamLevel::Low &&
            ram_level(700ull << 20, f1024, small_hard, none, kRamSustainedMs) == RamLevel::Critical &&
            ram_level(400ull << 20, f1024, small_hard, none, 0) == RamLevel::Critical;
        std::printf("ram level --ram-reserve-mib 1024 grace window               -> %s\n", grace_ok ? "ok" : "   <-- WRONG");
        fail |= !grace_ok;

        const std::string m_low = ram_stop_message(700ull << 20, f1024, small_hard, none, 0, 0);
        const std::string m_hard = ram_stop_message(400ull << 20, f1024, small_hard, none, 0, 0);
        const bool msgs_ok = m_low.find("RAM low (700 MiB free < 1024 MiB guard)") != std::string::npos &&
                             m_hard.find("RAM critical (400 MiB free < 512 MiB hard floor)") != std::string::npos;
        std::printf("ram stop --ram-reserve-mib 1024 messages                    -> %s\n", msgs_ok ? "ok" : "   <-- WRONG");
        fail |= !msgs_ok;
    }
    return fail;
}
// The size lock_resident is exercised with: the full 256 MiB where the locked-memory limit allows it, otherwise half
// of what the limit leaves. Zero means the limit is too low to lock anything meaningful.
uint64_t lock_test_bytes(bool& reduced) {
    const uint64_t want = 256ull << 20;
    reduced = false;
#if defined(_WIN32)
    return want;
#else
    struct rlimit rl {};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0 || rl.rlim_cur == RLIM_INFINITY) return want;
    // headroom for locks the process already holds (the engine's own allocations, thread stacks)
    const uint64_t limit = (uint64_t) rl.rlim_cur;
    if (limit >= want + (want >> 2)) return want;
    reduced = true;
    const uint64_t page = (uint64_t) sysconf(_SC_PAGE_SIZE);
    const uint64_t half = limit / 2 / page * page;
    return half >= 16 * page ? half : 0;
#endif
}
#if !defined(_WIN32)
// A child process with the given locked-memory limits locks 64 MiB: a soft limit below a hard one that holds the
// region is raised and the lock completes; a hard limit below the region stops it with the limit and the fix named.
int memlock_limit_cases() {
    int fail = 0;
    struct Case { const char* name; uint64_t soft, hard; bool want_ok; };
    const uint64_t MiB = 1ull << 20;
    const Case cases[] = {{"soft 8 MiB, hard unlimited", 8 * MiB, ~0ull, true},
                          {"soft and hard 8 MiB", 8 * MiB, 8 * MiB, false}};
    for (const Case& c : cases) {
        const pid_t pid = fork();
        if (pid == 0) {
            struct rlimit rl {};
            rl.rlim_cur = c.soft == ~0ull ? RLIM_INFINITY : (rlim_t) c.soft;
            rl.rlim_max = c.hard == ~0ull ? RLIM_INFINITY : (rlim_t) c.hard;
            if (setrlimit(RLIMIT_MEMLOCK, &rl) != 0) _exit(3);   // the parent's own hard limit is below the case
            const uint64_t bytes = 64 * MiB;
            void* p = std::malloc(bytes);
            std::memset(p, 1, bytes);
            const basalt::platform::LockResult r = basalt::platform::lock_resident(p, bytes);
            std::printf("memlock %-28s -> ok=%d locked=%llu MiB (%s)\n", c.name, (int) r.ok,
                        (unsigned long long) (r.locked_bytes >> 20), r.note.c_str());
            std::fflush(stdout);
            const bool good = c.want_ok ? (r.ok && r.locked_bytes == bytes)
                                        : (r.locked_bytes < bytes && r.note.find("ulimit -l") != std::string::npos &&
                                           r.note.find("LimitMEMLOCK") != std::string::npos);
            _exit(good ? 0 : 1);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        const int code = WIFEXITED(st) ? WEXITSTATUS(st) : 1;
        if (code == 3) { std::printf("memlock %-28s -> SKIPPED (this process's hard limit is lower)\n", c.name); continue; }
        if (code != 0) { std::printf("memlock %-28s -> WRONG\n", c.name); fail = 1; }
    }
    return fail;
}
#endif
}  // namespace memory_test

using namespace memory_test;

int main() {
    int fail_keeps = file_cache_keeps_cases() | ram_claim_cases() | ram_reserve_cases() | cgroup_reserve_cases() | read_ahead_cases() | drop_view_cases() |
                    working_set_ledger_cases() | guard_reclaim_cases() | reclaim_due_cases() | exhausted_message_cases() | ram_level_cases() |
                    admit_wait_cases() | guard_pause_cases() | stall_parse_cases() | stop_message_cases() |
#if !defined(_WIN32)
                    memlock_limit_cases() |
#endif
                    hugepages_hint_cases() | thp_defrag_cases() | thp_budget_cases() | collapse_cases() | commit_cases();
    bool reduced = false;
    const uint64_t bytes = lock_test_bytes(reduced);
    if (bytes == 0) {
        std::printf("lock_resident: SKIPPED, the locked-memory limit is too low to lock a region (raise ulimit -l)\n");
        std::printf("platform_memory_test: %s\n", fail_keeps ? "FAILED" : "OK (lock_resident skipped)");
        return fail_keeps;
    }
    if (reduced)
        std::printf("lock_resident: the 256 MiB case is SKIPPED, the locked-memory limit is lower; locking %llu KiB instead\n",
                    (unsigned long long) (bytes >> 10));
    void* p = std::malloc(bytes);
    if (p == nullptr) return 2;
    std::memset(p, 1, bytes);
    const basalt::platform::LockResult r = basalt::platform::lock_resident(p, bytes);
    std::printf("lock_resident: ok=%d locked=%llu KiB of %llu KiB (%s)\n", (int) r.ok,
                (unsigned long long) (r.locked_bytes >> 10), (unsigned long long) (bytes >> 10), r.note.c_str());
    int fail = !(r.ok && r.locked_bytes == bytes) || fail_keeps;
#if defined(_WIN32)
    // A successful lock proves nothing on its own: an elevated token locks the region with a soft minimum too. The
    // flag readback is what shows the quota call set the minimum as hard, and only a hard minimum keeps the locked
    // pages from being trimmed back out.
    SIZE_T ws_min = 0, ws_max = 0;
    DWORD ws_flags = 0;
    const bool hard_min = GetProcessWorkingSetSizeEx(GetCurrentProcess(), &ws_min, &ws_max, &ws_flags) &&
                          (ws_flags & QUOTA_LIMITS_HARDWS_MIN_ENABLE);
    std::printf("working set: min=%llu KiB max=%llu KiB hard-min=%d%s\n", (unsigned long long) (ws_min >> 10),
                (unsigned long long) (ws_max >> 10), (int) hard_min, hard_min ? "" : "   <-- WRONG");
    fail |= r.ok && !hard_min;
#endif
    basalt::platform::unlock_resident(p, bytes);
#if defined(_WIN32)
    // Released, the process's own minimum is back: the locked bytes took their room with them.
    SIZE_T back_min = 0, back_max = 0;
    DWORD back_flags = 0;
    const bool restored = GetProcessWorkingSetSizeEx(GetCurrentProcess(), &back_min, &back_max, &back_flags) &&
                          back_min < ws_min && !(back_flags & QUOTA_LIMITS_HARDWS_MIN_ENABLE);
    std::printf("working set after unlock: min=%llu KiB%s\n", (unsigned long long) (back_min >> 10),
                restored ? "" : "   <-- WRONG");
    fail |= !restored;
#endif
    // With a progress callback the lock runs in chunks: the counts only rise and the last one is the whole region.
    std::vector<uint64_t> seen;
    const basalt::platform::LockResult rp =
        basalt::platform::lock_resident(p, bytes, [&](uint64_t done) { seen.push_back(done); });
    bool rising = !seen.empty() && seen.back() == bytes;
    for (size_t i = 1; i < seen.size(); ++i) rising = rising && seen[i] > seen[i - 1];
    std::printf("lock_resident with progress: ok=%d %zu reports%s\n", (int) rp.ok, seen.size(),
                rising ? "" : "   <-- WRONG");
    fail |= !(rp.ok && rp.locked_bytes == bytes && rising);
    basalt::platform::unlock_resident(p, bytes);
    std::free(p);
    std::printf("platform_memory_test: %s\n", fail ? "FAILED" : "OK");
    // Watchdog rapid start/stop/restart cycling must join cleanly without racing or leaking threads.
    for (int i = 0; i < 5; ++i) {
        basalt::platform::start_memory_watchdog(1);
        basalt::platform::stop_memory_watchdog();
    }
    return fail;
}
