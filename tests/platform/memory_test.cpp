// tests/platform/memory_test.cpp - lock_resident on 256 MiB (or what the locked-memory limit allows), the RAM floor, the
// file cache decisions and the read-ahead hint on a mapped file view (CPU only, no GPU, no model; one temp file).
#include "basalt/platform/memory.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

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


namespace {
uint64_t gib(double g) { return (uint64_t) (g * 1073741824.0); }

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
    return fail;
}
// The engine's own RAM cap (--ram-budget-mib): the pure budget_room, the flip of ram_budget()'s semantics, and the
// guard's floor judged inside the budget
int ram_budget_cases() {
    using namespace basalt::platform;
    int fail = 0;
    auto check = [&](const char* what, uint64_t got, uint64_t want) {
        const bool ok = got == want;
        std::printf("ram budget %-62s %8llu%s\n", what, (unsigned long long) got, ok ? "" : "   <-- WRONG");
        fail |= !ok;
    };
    const uint64_t G = (uint64_t) 1073741824;
    // the pure helper: what a total-footprint cap leaves for a new allocation
    check("the margin-0 room", budget_room(8 * G, 3 * G), (8 - 3) * G);
    check("the RAM margin room", budget_room(8 * G, 3 * G, 2 * G), (8 - 3 - 2) * G);
    check("own at the budget", budget_room(8 * G, 8 * G, 2 * G), 0);
    check("own plus margin past the budget", budget_room(8 * G, 7 * G, 2 * G), 0);
    check("own at zero", budget_room(8 * G, 0, 2 * G), (8 - 2) * G);

    // the default is off
    check("the default is off", ram_budget_bytes(), 0);
    check("off: not budgeted", ram_budget_on() ? 1 : 0, 0);

    set_ram_budget(8 * G);
    check("the budget is set", ram_budget_bytes(), 8 * G);
    check("on: budgeted", ram_budget_on() ? 1 : 0, 1);

    // ram_budget() with the budget on: the budget minus this process's own, less the reserve; an unreadable own usage
    // is fail-closed to 0 (not the off-mode UINT64_MAX).  The process's own RSS drifts between the room's internal
    // reading and any later one, so the room is checked by the drift-independent invariant, not an exact number.
    set_ram_reserve(2 * G);
    bool known = false;
    const uint64_t room = ram_budget(&known);
    if (known) {
        // the room plus the reserve never exceeds the budget (room = budget - own - reserve), independent of drift
        const bool sane = room + 2 * G <= 8 * G;
        const uint64_t own = (uint64_t) process_memory().rss_mib << 20;
        std::printf("ram budget %-62s %8llu (own now %llu MiB)%s\n", "the budgeted room (room + reserve <= budget)",
                    (unsigned long long) room, (unsigned long long) (own >> 20), sane ? "" : "   <-- WRONG");
        fail |= !sane;
    } else {
        check("the budgeted room (no reading, fail-closed to 0)", room, 0);
    }
    set_ram_reserve(kDefaultRamReserveBytes);

    // the guard's floor inside the budget: the guarded reading is the budget's remaining (one byte when exhausted, a 0
    // reading meaning "no reading"), judged against the reserve by the unchanged ram_below_floor
    check("exactly at the reserve is not below", ram_below_floor(2 * G, 2 * G) ? 1 : 0, 0);
    check("the guard stops when the budget is exhausted", ram_below_floor(1, 2 * G) ? 1 : 0, 1);

    set_ram_budget(0);
    return fail;
}
// The guarded reading the RAM guard and the load watchdog sample (guarded_ram_room): the host free RAM off, the
// budget's remaining when budgeted, and the 1-byte exhaustion sentinel when the budget is gone.
int guarded_room_cases() {
    using namespace basalt::platform;
    int fail = 0;
    auto check = [&](const char* what, uint64_t got, uint64_t want) {
        const bool ok = got == want;
        std::printf("guarded room %-60s %8llu%s\n", what, (unsigned long long) got, ok ? "" : "   <-- WRONG");
        fail |= !ok;
    };
    // off: the host free-RAM reading (both read the host's free RAM; a little drift between the two reads is fine)
    const uint64_t off_room = guarded_ram_room();
    const uint64_t off_host = available_memory();
    const bool off_ok = off_room >= off_host - (4ull << 20) && off_host >= off_room - (4ull << 20);
    std::printf("guarded room %-60s %8llu vs %8llu%s\n", "off: the host free-RAM reading",
                (unsigned long long) off_room, (unsigned long long) off_host, off_ok ? "" : "   <-- WRONG");
    fail |= !off_ok;

    // budget on, 1 byte: below any real process RSS, so exhausted, the 1-byte sentinel (never 0, which means "none");
    // with an unreadable own RSS the reading is the budget minus 0, which is 1 too, so the expectation holds either way
    const uint64_t own = (uint64_t) process_memory().rss_mib << 20;
    set_ram_budget(1);
    check("budget on, exhausted: exactly 1", guarded_ram_room(), 1);

    // own_rss_bytes reads the process's own resident bytes: nonzero wherever the test runs
    check("own_rss_bytes reads nonzero", own_rss_bytes() > 0 ? 1 : 0, 1);

    // budget on, generous: the budget's remaining (own only rises during the test, so the room is bounded, not exact)
    const uint64_t budget = own + (8ull << 30);
    set_ram_budget(budget);
    const uint64_t room = guarded_ram_room();
    const uint64_t now = own_rss_bytes();   // byte-granular, the same reading the guarded room takes
    const bool sane = now <= budget && room >= budget - now && room <= budget;
    std::printf("guarded room %-60s %8llu (own now %llu MiB)%s\n", "budget on: the budget's remaining",
                (unsigned long long) room, (unsigned long long) (now >> 20), sane ? "" : "   <-- WRONG");
    fail |= !sane;

    set_ram_budget(0);   // restore off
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
        for (uint64_t i = 0; i < bytes; i += 4096) sink = (uint8_t) (sink + base[i]);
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
// The budget-on branch of ram_exhausted_message(): the exhausted reading is the budget's remaining (the 1-byte
// sentinel when it is gone), and the fix is the budget itself: --resident-budget-gib is never offered
int exhausted_message_budget_cases() {
    using basalt::platform::ram_exhausted_message;
    using basalt::platform::set_ram_budget;
    int fail = 0;
    auto check = [&](const char* what, bool ok) {
        std::printf("ram message %-56s %s%s\n", what, ok ? "ok" : "", ok ? "" : "   <-- WRONG");
        fail |= !ok;
    };
    const uint64_t margin = gib(4.0);
    set_ram_budget(gib(8.0));   // budget on; restored below
    const std::string exhausted = ram_exhausted_message(1, true, gib(60.0), margin);   // the 1-byte exhaustion sentinel
    const std::string some_left = ram_exhausted_message(512ull << 20, false, 0, margin);
    set_ram_budget(0);   // restore off
    check("exhausted names the budget's remaining (0 MiB)", exhausted.find("0 MiB left in the RAM budget") != std::string::npos);
    check("exhausted says raise --ram-budget-mib", exhausted.find("raise --ram-budget-mib") != std::string::npos);
    check("exhausted does not offer --resident-budget-gib", exhausted.find("--resident-budget-gib") == std::string::npos);
    check("exhausted does not offer --mmap-experts", exhausted.find("--mmap-experts") == std::string::npos);
    check("room left names the MiB (512)", some_left.find("512 MiB left in the RAM budget") != std::string::npos);
    check("room left says raise --ram-budget-mib", some_left.find("raise --ram-budget-mib") != std::string::npos);
    check("room left does not offer --resident-budget-gib", some_left.find("--resident-budget-gib") == std::string::npos);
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
    start_ram_guard(0);
    ram_guard_pause(true);
    ram_guard_pause(false);
    check("floor 0, unpaused: the level is ok", ram_guard_level() == RamLevel::Ok);
    ram_guard_pause(true);
    start_ram_guard(~0ull >> 1);   // every reading below the floor
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    check("paused, readings below the floor: the level stays ok", ram_guard_level() == RamLevel::Ok);
    const uint64_t drops = ram_guard_drops();
    ram_guard_pause(false);
    check("unpaused below the floor: low at once", ram_guard_level() != RamLevel::Ok);
    check("... counted as one drop", ram_guard_drops() == drops + 1);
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
    // with a RAM budget set, the "engine grew" stop names --ram-budget-mib (not --resident-budget-gib)
    {
        set_ram_budget(gib(8.0));
        const std::string m = ram_stop_message(gib(3139.0 / 1024), floor, hard, none, gib(0.5), gib(1.5));
        const bool names_budget_flag = m.find("raise --ram-budget-mib") != std::string::npos;
        const bool names_old_flag = m.find("--resident-budget-gib") != std::string::npos;
        const bool ok = names_budget_flag && !names_old_flag;
        std::printf("ram stop (budget on, engine grew)                          -> %s%s\n", m.c_str(), ok ? "" : "   <-- WRONG");
        fail |= !ok;
        set_ram_budget(0);   // restore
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
// The transparent-hugepage hint on aligned, small, unaligned and null ranges. Whether the OS actually promotes pages
// depends on kernel policy and is not what the seam promises, so this asserts every shape returns without faulting
// and leaves bytes intact.
int hugepages_hint_cases() {
    using namespace basalt::platform;
    int fail = 0;
    constexpr uint64_t kHuge = 2ull << 20;
    constexpr uint64_t kBytes = 2 * kHuge;

    advise_hugepages(nullptr, kHuge);
    std::printf("hugepages hint %-54s -> returned\n", "null pointer");

    std::vector<uint8_t> small(4096, 0x5a);
    advise_hugepages(small.data(), 0);
    advise_hugepages(small.data(), small.size());
    advise_hugepages(small.data(), kHuge - 1);
    bool small_ok = true;
    for (uint8_t b : small) small_ok &= b == 0x5a;
    std::printf("hugepages hint %-54s -> %s%s\n", "small ranges (< 2 MiB)", small_ok ? "bytes intact" : "bytes CHANGED",
                small_ok ? "" : "   <-- WRONG");
    fail |= !small_ok;

    auto* buf = (uint8_t*) alloc_aligned((size_t) kBytes, (size_t) kHuge);
    if (buf == nullptr) {
        std::printf("hugepages hint %-54s   <-- alloc_aligned failed\n", "4 MiB aligned allocation");
        return fail | 1;
    }
    // Hint before first touch, matching alloc_ram, then verify data survives a second hint and an unaligned interior hint.
    advise_hugepages(buf, kBytes);
    for (uint64_t i = 0; i < kBytes; i += 4096) buf[i] = (uint8_t) ((i >> 12) * 17u + 3u);
    buf[kBytes - 1] = 0xc3;
    advise_hugepages(buf, kBytes);
    advise_hugepages(buf + 123, kHuge);
    bool intact = buf[kBytes - 1] == 0xc3;
    for (uint64_t i = 0; i < kBytes; i += 4096)
        intact &= buf[i] == (uint8_t) ((i >> 12) * 17u + 3u);
    std::printf("hugepages hint %-54s -> %s%s\n", "4 MiB 2 MiB-aligned range", intact ? "bytes intact" : "bytes CHANGED",
                intact ? "" : "   <-- WRONG");
    fail |= !intact;
    free_aligned(buf);
    return fail;
}
// The transparent-hugepage defrag decision the huge-page requests are gated on: the mode named by a sysfs line,
// and which of those modes put a huge-page fault on synchronous reclaim and compaction.
int thp_defrag_cases() {
    using namespace basalt::platform;
    int fail = 0;
    struct Case {
        const char* line;
        const char* mode;
        bool stalls;
    };
    const Case cases[] = {
        {"always defer defer+madvise [madvise] never", "madvise", true},
        {"[always] madvise never", "always", true},
        {"always [defer+madvise] defer madvise never", "defer+madvise", true},
        {"always [defer] defer+madvise madvise never", "defer", false},
        {"always defer defer+madvise madvise [never]", "never", false},
        {"always defer defer+madvise madvise never", "", false},
        {"", "", false},
        {"always [defer", "", false},
    };
    for (const Case& c : cases) {
        const std::string mode = thp_defrag_mode(c.line);
        const bool stalls = thp_defrag_stalls(mode);
        const bool ok = mode == c.mode && stalls == c.stalls;
        std::printf("thp defrag %-44s -> mode %-14s stalls %-3s%s\n", c.line, mode.c_str(), stalls ? "yes" : "no",
                    ok ? "" : "   <-- WRONG");
        fail |= !ok;
    }
    const bool set_ok = thp_defrag_stalls("always") && thp_defrag_stalls("madvise") &&
                        thp_defrag_stalls("defer+madvise") && !thp_defrag_stalls("defer") &&
                        !thp_defrag_stalls("never") && !thp_defrag_stalls("sometimes");
    std::printf("thp defrag %-44s -> %s\n", "stall set {always, madvise, defer+madvise}", set_ok ? "ok" : "   <-- WRONG");
    fail |= !set_ok;
    const bool def_ok = thp_default_faults_stall("always", "always") &&
                        !thp_default_faults_stall("always", "madvise") &&
                        !thp_default_faults_stall("madvise", "always") &&
                        !thp_default_faults_stall("madvise", "madvise") &&
                        !thp_default_faults_stall("always", "defer") &&
                        !thp_default_faults_stall("never", "always");
    std::printf("thp defrag %-44s -> %s\n", "default-fault stall (always+always only)", def_ok ? "ok" : "   <-- WRONG");
    fail |= !def_ok;
    return fail;
}

// Ready-hugepage buddyinfo parsing, CMA/cgroup/margin budgeting, and multi-allocation tracker for stalling defrag.
int thp_budget_cases() {
    using namespace basalt::platform;
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;
    int fail = 0;
    auto check = [&](const char* name, bool ok) {
        std::printf("thp budget %-48s -> %s\n", name, ok ? "ok" : "WRONG");
        fail |= !ok;
    };

    // 1. /proc/buddyinfo parsing: 4 KiB pages (order 9 = 2 MiB, order 10 = 4 MiB); DMA and DMA32 skipped when Normal exists.
    const char* single_node =
        "Node 0, zone      DMA      0      0      0      0      0      0      0      0      1      5     10 \n"
        "Node 0, zone    DMA32    100     50     20     10      5      2      1      1      1     20     30 \n"
        "Node 0, zone   Normal    200    100     50     25     12      6      3      2      1    100    250 \n";
    // Normal: 100*2 + 250*4 = 1200 MiB (DMA's 50 MiB and lowmem-reserved DMA32's 160 MiB excluded).
    check("buddyinfo single-node skips DMA & DMA32", thp_ready_huge_bytes(single_node, 4096) == 1200 * MiB);

    // Fragmented Normal (0 order 9+) with 2 GiB free in DMA32 -> must report 0 (DMA32 is lowmem-reserved).
    const char* frag_normal =
        "Node 0, zone    DMA32      0      0      0      0      0      0      0      0      0      0    512 \n"
        "Node 0, zone   Normal  50000  20000      0      0      0      0      0      0      0      0      0 \n";
    check("buddyinfo fragmented Normal ignores DMA32", thp_ready_huge_bytes(frag_normal, 4096) == 0);

    // Small <= 4 GiB node without Normal falls back to DMA32.
    const char* dma32_only =
        "Node 0, zone      DMA      0      0      0      0      0      0      0      0      1      5     10 \n"
        "Node 0, zone    DMA32    100     50     20     10      5      2      1      1      1     20     30 \n";
    check("buddyinfo DMA32-only node uses DMA32", thp_ready_huge_bytes(dma32_only, 4096) == 160 * MiB);

    // 64 KiB ARM64 pages with 512 MiB PMD huge pages (order 13 = 512 MiB): lower orders ignored, order 13 counted.
    const char* arm64_64k = "Node 0, zone Normal 10 20 30 40 50 100 50 0 0 0 0 0 0 3\n";
    check("buddyinfo 64 KiB pages 512 MiB PMD (order 13)",
          thp_ready_huge_bytes(arm64_64k, 65536, 512 * MiB) == 1536 * MiB);

    // Multi-node balanced: Node 0 = 4 GiB, Node 1 = 4 GiB -> 8 GiB.
    const char* numa_bal =
        "Node 0, zone Normal 10 0 0 0 0 0 0 0 0 0 1024\n"
        "Node 1, zone Normal 10 0 0 0 0 0 0 0 0 0 1024\n";
    check("buddyinfo multi-node balanced", thp_ready_huge_bytes(numa_bal, 4096) == 8 * GiB);

    // Multi-node asymmetric: Node 0 fragmented (only 4 KiB free, 0 order 9+), Node 1 has 4 GiB -> 0.
    const char* numa_asym =
        "Node 0, zone Normal 50000 0 0 0 0 0 0 0 0 0 0\n"
        "Node 1, zone Normal 10 0 0 0 0 0 0 0 0 0 1024\n";
    check("buddyinfo multi-node fragmented node caps to 0", thp_ready_huge_bytes(numa_asym, 4096) == 0);

    // Multi-node with empty device-only node: Node 1 has zero free pages -> ignored, Node 0 keeps 4 GiB.
    const char* numa_empty =
        "Node 0, zone Normal 10 0 0 0 0 0 0 0 0 0 1024\n"
        "Node 1, zone Normal 0 0 0 0 0 0 0 0 0 0 0\n";
    check("buddyinfo skips unpopulated node", thp_ready_huge_bytes(numa_empty, 4096) == 4 * GiB);

    check("buddyinfo invalid page/huge size / empty",
          thp_ready_huge_bytes(single_node, 0) == 0 && thp_ready_huge_bytes(single_node, 3000) == 0 &&
              thp_ready_huge_bytes(single_node, 4 * MiB) == 0 &&
              thp_ready_huge_bytes(single_node, 4096, 3 * MiB) == 0 && thp_ready_huge_bytes("", 4096) == 0);

    // 2. thp_safe_huge_bytes policy & budget cases.
    ThpBudgetInput base;
    base.enabled = "madvise";
    base.defrag = "madvise";
    base.request = 60 * GiB;
    base.ready_huge = 100 * GiB;
    base.mem_free = 110 * GiB;
    base.total_ram = 128 * GiB;   // margin = clamp(4 GiB, 256 MiB, 4 GiB) = 4 GiB
    check("default madvise+madvise with ready pool -> full", thp_safe_huge_bytes(base) == 60 * GiB);

    {
        ThpBudgetInput in = base;
        in.enabled = "never";
        check("enabled=never -> 0", thp_safe_huge_bytes(in) == 0);
    }
    {
        ThpBudgetInput in = base;
        in.defrag = "defer";
        in.ready_huge = 0;
        check("defrag=defer -> full even with 0 ready", thp_safe_huge_bytes(in) == 60 * GiB);
    }
    {
        // #1283 fragmented host: enabled=always, defrag=madvise, only 2 GiB ready (< 4 GiB margin) -> 0.
        ThpBudgetInput in = base;
        in.enabled = "always";
        in.ready_huge = 2 * GiB;
        check("fragmented #1283 host -> 0", thp_safe_huge_bytes(in) == 0);
    }
    {
        // Partial ready pool: 34 GiB ready - 4 GiB margin = 30 GiB granted of 60 GiB requested.
        ThpBudgetInput in = base;
        in.ready_huge = 34 * GiB;
        check("partial ready pool -> 30 of 60 GiB", thp_safe_huge_bytes(in) == 30 * GiB);
    }
    {
        // CMA subtraction: 10 GiB ready - 8 GiB CmaFree - 1 GiB margin (32 GiB RAM) = 1 GiB.
        ThpBudgetInput in = base;
        in.total_ram = 32 * GiB;
        in.ready_huge = 10 * GiB;
        in.mem_free = 12 * GiB;
        in.cma_free = 8 * GiB;
        check("CMA free subtracted conservatively", thp_safe_huge_bytes(in) == 1 * GiB);
    }
    {
        // Cgroup non-reclaim cap: host has 100 GiB ready, container only 10 GiB under memory.max -> 6 GiB.
        ThpBudgetInput in = base;
        in.cgroup_free = 10 * GiB;
        check("cgroup non-reclaim cap -> 6 GiB", thp_safe_huge_bytes(in) == 6 * GiB);
    }

    // 3. ThpBudgetTracker across sequential unfaulted allocations (40 layers x 2 GiB with 30 GiB safe pool).
    ThpBudgetTracker tr;
    uint64_t total_granted = 0;
    ThpBudgetInput layer = base;
    layer.request = 2 * GiB;
    layer.ready_huge = 34 * GiB;   // safe = 30 GiB
    uint64_t rss = 1 * GiB, vsize = 2 * GiB;
    for (int l = 0; l < 40; ++l) {
        vsize += 2 * GiB;
        total_granted += tr.reserve(layer, rss, vsize);
    }
    check("tracker caps 40 unfaulted 2 GiB layers to 30 GiB", total_granted == 30 * GiB && tr.outstanding == 30 * GiB);

    // After LoadPlan faults 30 GiB into RSS, outstanding retires to 0 and fresh buddyinfo grants new THP.
    rss += 30 * GiB;
    ThpBudgetInput ple = base;
    ple.request = 10 * GiB;
    ple.ready_huge = 20 * GiB;     // safe = 16 GiB
    const uint64_t ple_grant = tr.reserve(ple, rss, vsize);
    check("tracker retires outstanding on RSS growth", ple_grant == 10 * GiB && tr.outstanding == 10 * GiB);

    // Failed madvise rolls back outstanding budget cleanly.
    tr.release(4 * GiB);
    check("tracker release rolls back failed grant", tr.outstanding == 6 * GiB);

    // Unmapping an unfaulted region shrinks vsize and retires its outstanding grant.
    vsize -= 10 * GiB;
    ThpBudgetInput after_unmap = ple;
    after_unmap.request = 16 * GiB;
    const uint64_t after_grant = tr.reserve(after_unmap, rss, vsize);
    check("tracker retires outstanding on VSize shrink", after_grant == 16 * GiB);

    return fail;
}
// Collapsing a region filled on base pages into huge pages: the bytes survive, ranges without a whole 2 MiB part are
// left alone, and where the kernel collapses (MADV_COLLAPSE) the range's pages are huge afterwards.
int collapse_cases() {
    using namespace basalt::platform;
    constexpr uint64_t kHuge = 2ull << 20, kBytes = 8ull << 20;
    int fail = 0;
    const bool null_ok = collapse_hugepages(nullptr, kBytes) == Collapse::Unavailable;
    std::printf("collapse %-50s -> %s%s\n", "null pointer", null_ok ? "unavailable" : "WRONG", null_ok ? "" : "   <-- WRONG");
    fail |= !null_ok;
    std::vector<uint8_t> small(4096, 0x5a);
    const bool small_ok = collapse_hugepages(small.data(), small.size()) == Collapse::Unavailable;
    std::printf("collapse %-50s -> %s%s\n", "range under 2 MiB", small_ok ? "unavailable" : "WRONG", small_ok ? "" : "   <-- WRONG");
    fail |= !small_ok;
    auto* buf = (uint8_t*) alloc_aligned((size_t) kBytes, (size_t) kHuge);
    if (buf == nullptr) {
        std::printf("collapse %-50s   <-- alloc_aligned failed\n", "8 MiB aligned allocation");
        return fail | 1;
    }
    for (uint64_t i = 0; i < kBytes; i += 4096) buf[i] = (uint8_t) ((i >> 12) * 29u + 7u);   // base pages: no hint was given
    const Collapse c = collapse_hugepages(buf + 123, kBytes - 123);   // the aligned interior only
    bool intact = true;
    for (uint64_t i = 0; i < kBytes; i += 4096) intact &= buf[i] == (uint8_t) ((i >> 12) * 29u + 7u);
    std::printf("collapse %-50s -> %s, bytes %s%s\n", "8 MiB filled range, unaligned start",
                c == Collapse::Done ? "collapsed" : c == Collapse::Deferred ? "deferred" : "unavailable",
                intact ? "intact" : "CHANGED", intact ? "" : "   <-- WRONG");
    fail |= !intact;
#if !defined(_WIN32)
    if (c == Collapse::Done) {   // the kernel says it collapsed: AnonHugePages of the range's mapping is non-zero
        std::ifstream sm("/proc/self/smaps");
        std::string line;
        uint64_t huge_kb = 0;
        bool in_range = false;
        while (std::getline(sm, line)) {
            unsigned long long lo = 0, hi = 0;
            if (std::sscanf(line.c_str(), "%llx-%llx ", &lo, &hi) == 2) in_range = (uintptr_t) buf >= lo && (uintptr_t) buf < hi;
            else if (in_range && line.rfind("AnonHugePages:", 0) == 0) huge_kb = std::strtoull(line.c_str() + 14, nullptr, 10);
        }
        const bool huge = huge_kb >= (kBytes - 2 * kHuge) / 1024;
        std::printf("collapse %-50s -> %llu kB huge%s\n", "AnonHugePages after a collapse", (unsigned long long) huge_kb,
                    huge ? "" : "   <-- WRONG");
        fail |= !huge;
    }
#endif
    free_aligned(buf);
    return fail;
}
}  // namespace

int main() {
    int fail_keeps = file_cache_keeps_cases() | ram_reserve_cases() | ram_budget_cases() | guarded_room_cases() |
                    read_ahead_cases() | drop_view_cases() | guard_reclaim_cases() | reclaim_due_cases() |
                    exhausted_message_cases() | exhausted_message_budget_cases() | ram_level_cases() | admit_wait_cases() | guard_pause_cases() |
                    stall_parse_cases() | stop_message_cases() |
#if !defined(_WIN32)
                    memlock_limit_cases() |
#endif
                    hugepages_hint_cases() | thp_defrag_cases() | thp_budget_cases() | collapse_cases();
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
    basalt::platform::unlock_resident(p, bytes);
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
