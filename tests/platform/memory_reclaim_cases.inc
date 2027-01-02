// The serve guard with a view handed to it: Windows and WSL2 give it back; native Linux leaves it mapped. The bytes read
// back as written; once the view is withdrawn the guard leaves it alone. The floor is left at 0 afterwards, so the guard
// thread never reads low again.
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
    int view_fd = -1;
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
    view_fd = ::open(path.c_str(), O_RDWR);
    if (view_fd >= 0) {
        const bool clean = fsync(view_fd) == 0;   // dirty pages cannot be discarded by the cache hint
        void* view = clean ? mmap(nullptr, (size_t) bytes, PROT_READ, MAP_PRIVATE, view_fd, 0) : MAP_FAILED;
        if (view != MAP_FAILED) base = (const uint8_t*) view;
    }
#endif
    if (base == nullptr) {
#if !defined(_WIN32)
        if (view_fd >= 0) ::close(view_fd);
#endif
        std::printf("guard view %-57s   <-- cannot map\n", "read-only view");
        std::filesystem::remove(path);
        return 1;
    }
    const uint64_t page = system_page_size();
    auto touch = [&]() {
        volatile uint8_t sink = 0;
        // A sequential scan can lose its first pages before we measure residency. Visit every page once
        // in a nonsequential order. The odd stride is coprime to the power-of-two page count.
        const uint64_t pages = bytes / page;
        for (uint64_t i = 0; i < pages; ++i) sink = (uint8_t) (sink + base[(i * 257 % pages) * page]);
    };
    auto intact = [&]() {
        for (uint64_t i = 0; i < bytes; i += 997) if (base[i] != pattern[i]) return false;
        return base[bytes - 1] == pattern[bytes - 1];
    };
    // the share of the view's pages in the process's working set; -1 where it is not measured
    auto resident = [&]() -> double {
#if defined(_WIN32)
        const uint64_t pages = bytes / page;
        std::vector<PSAPI_WORKING_SET_EX_INFORMATION> ws(pages);
        for (uint64_t i = 0; i < pages; ++i) ws[i].VirtualAddress = (PVOID) (base + i * page);
        if (!QueryWorkingSetEx(GetCurrentProcess(), ws.data(), (DWORD) (pages * sizeof ws[0]))) return 0.0;
        uint64_t in = 0;
        for (const PSAPI_WORKING_SET_EX_INFORMATION& w : ws) in += w.VirtualAttributes.Valid;
        return (double) in / (double) pages;
#else
        const int pm = ::open("/proc/self/pagemap", O_RDONLY);
        if (pm < 0) return -1.0;
        const uint64_t pages = bytes / page;
        const uint64_t first = (uintptr_t) base / page;
        uint64_t in = 0;
        for (uint64_t i = 0; i < pages; ++i) {
            uint64_t entry = 0;
            if (pread(pm, &entry, sizeof entry, (off_t) ((first + i) * sizeof entry)) != (ssize_t) sizeof entry) {
                ::close(pm);
                return -1.0;
            }
            in += entry >> 63;
        }
        ::close(pm);
        return (double) in / (double) pages;
#endif
    };
    // Linux mincore sees the file cache even after this process's mappings have gone.
    auto cached = [&]() -> double {
#if defined(_WIN32)
        return -1.0;
#else
        const uint64_t pages = bytes / page;
        std::vector<unsigned char> ws(pages);
        if (mincore((void*) base, (size_t) bytes, ws.data()) != 0) return -1.0;
        uint64_t in = 0;
        for (const unsigned char b : ws) in += b & 1;
        return (double) in / (double) pages;
#endif
    };
    // half a GiB under the physical-RAM reading the guard compares against: inside the guard's lead without reading as
    // low (even when Windows commit charge is lower than free physical RAM); set again on every poll so drift does not
    // carry the reading out of the lead
    auto near_floor = [] {
        HostMemory hm;
        const uint64_t a = host_available_memory(hm) ? hm.physical().available : available_memory();
        return a > (512ull << 20) ? a - (512ull << 20) : 0;
    };
    auto report = [&](const char* what, double share, bool ok) {
        if (share < 0) std::printf("guard view %-57s -> %s%s\n", what, ok ? "ok" : "failed", ok ? "" : "   <-- WRONG");
        else std::printf("guard view %-57s -> %.0f%% resident%s\n", what, share * 100.0, ok ? "" : "   <-- WRONG");
        fail |= !ok;
    };
    const bool measured = resident() >= 0;
    const bool wsl = host_os_name() == "WSL2";

    touch();
    const double before = resident();
    report("read, before the guard has it", before, !measured || before > 0.9);
    const double cache_before = cached();
    report("read, the file cache before reclaim", cache_before, !wsl || cache_before > 0.9);

    ram_guard_reclaim_view(base, bytes, view_fd);
    const bool idle_enabled = ram_guard_idle_reclaim_enabled();
    report("idle reclaim enabled only on WSL2", idle_enabled ? 1.0 : 0.0, idle_enabled == wsl);
#if !defined(_WIN32)
    if (view_fd >= 0) {
        ::close(view_fd);
        view_fd = -1;
    }
#endif
    ram_guard_reclaim_idle();
    double given = before;
    for (int i = 0; i < 60; ++i) {
        start_ram_guard(near_floor());
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        given = resident();
        if (measured && given < 0.1) break;
    }
#if defined(_WIN32)
    const bool expect_reclaim = true;
#else
    const bool expect_reclaim = wsl;
#endif
    report("handed to the guard and reclaimed", given, !measured || (expect_reclaim ? given < 0.1 : given > 0.9));
    const double cache_given = cached();
    report("after idle reclaim, the file cache", cache_given, !wsl || cache_given < 0.1);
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
    ram_guard_refresh();
    report("refresh after floor reset reports ok", -1.0, ram_guard_level() == RamLevel::Ok);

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
    check("watermark below refill step: no underflow", reclaim_due(step / 4, floor, lead, step / 2, 10000), false);
    // Transient external pressure drops post-reclaim availability under one refill chunk: rising availability updates
    // the high-water mark so future drops reclaim once a refill chunk is consumed and cooldown has elapsed.
    uint64_t latched = step / 2;
    latched = reclaim_after_update(0, latched);
    check("unknown reading preserves watermark", latched == step / 2, true);
    latched = reclaim_after_update(floor + lead + step, latched);
    check("full recovery raises high-water mark above lead", latched == floor + lead + step, true);
    check("dip after recovery still obeys cooldown", reclaim_due(floor + lead - 1, floor, lead, latched, 100), false);
    check("dip after recovery reclaims once cooldown expires", reclaim_due(floor + lead - 1, floor, lead, latched, 250), true);
    // Jitter at the edge of the lead band (alternating floor+lead and floor+lead-1 MiB every 100 ms) must not
    // clear the watermark or trigger repeated view walks.
    {
        const uint64_t mib = 1ull << 20;
        uint64_t edge_after = floor + lead - mib;
        uint64_t since_ms = 0;
        int due_count = 0;
        for (int i = 0; i < 10; ++i) {
            const uint64_t sample = (i % 2 == 0) ? (floor + lead) : (floor + lead - mib);
            since_ms += 100;
            edge_after = reclaim_after_update(sample, edge_after);
            if (reclaim_due(sample, floor, lead, edge_after, since_ms)) {
                ++due_count;
                edge_after = sample;
                since_ms = 0;
            }
        }
        check("lead-edge 1 MiB jitter triggers zero reclaims", due_count == 0, true);
    }
    // Repeated full crossings above floor+lead+refill still respect the 250 ms cooldown between reclaims.
    {
        uint64_t cross_after = floor + lead - (1ull << 20);
        uint64_t since_ms = 0;
        int due_count = 0;
        const uint64_t seq[] = {
            floor + lead + step, floor + lead - 1,   // 100 ms, 200 ms: still in cooldown
            floor + lead + step, floor + lead - 1,   // 300 ms, 400 ms: cooldown elapsed -> fires once
            floor + lead + step, floor + lead - 1,   // 100 ms, 200 ms after reclaim: held by cooldown again
        };
        for (uint64_t sample : seq) {
            since_ms += 100;
            cross_after = reclaim_after_update(sample, cross_after);
            if (reclaim_due(sample, floor, lead, cross_after, since_ms)) {
                ++due_count;
                cross_after = sample;
                since_ms = 0;
            }
        }
        check("repeated full crossings stay gated by cooldown", due_count == 1, true);
    }
    // Partial recovery inside the lead band raises the watermark so subsequent view refill triggers reclaim again.
    uint64_t partial = step / 2;
    partial = reclaim_after_update(floor + lead - step, partial);
    check("partial recovery raises watermark inside lead band", partial == floor + lead - step, true);
    check("steady after partial recovery does not churn", reclaim_due(partial, floor, lead, partial, 10000), false);
    check("subsequent chunk drop after partial recovery reclaims", reclaim_due(partial - step, floor, lead, partial, 250), true);
    // Immediate guard refresh stays safe when the guard is running or idle.
    ram_guard_refresh();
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
