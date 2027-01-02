void test_cgroup_memory_budget() {
    using namespace basalt::platform;
    constexpr uint64_t GiB = 1ull << 30;
    uint64_t bytes = 0;

    CgroupMemoryStat clean_cache{40 * GiB, 32 * GiB, 0, 0, true};
    require(cgroup_available_bytes(56 * GiB, clean_cache, bytes), "valid cgroup memory.stat was rejected");
    require(bytes == 48 * GiB - 56 * GiB / 64, "clean inactive file cache was not credited against the cgroup cap");

    CgroupMemoryStat dirty_cache{40 * GiB, 32 * GiB, 4 * GiB, 2 * GiB, true};
    require(cgroup_available_bytes(56 * GiB, dirty_cache, bytes), "valid dirty-cache counters were rejected");
    require(bytes == 42 * GiB - 56 * GiB / 64, "dirty/writeback pages were incorrectly counted as reclaimable");

    CgroupMemoryStat oversized_inactive{10 * GiB, 20 * GiB, 0, 0, true};
    require(cgroup_available_bytes(12 * GiB, oversized_inactive, bytes),
            "valid oversized inactive-file counter was rejected");
    require(bytes == 12 * GiB - 12 * GiB / 64, "inactive-file accounting exceeded charged current usage");

    const uint64_t max = std::numeric_limits<uint64_t>::max();
    CgroupMemoryStat large_counters{max, max, max - 1, max, true};
    require(cgroup_available_bytes(max, large_counters, bytes),
            "large memory.stat counters were rejected");
    require(bytes == 0, "dirty/writeback subtraction overflowed or escaped the usage cap");

    CgroupMemoryStat usage_over_limit{60 * GiB, 0, 0, 0, true};
    require(cgroup_available_bytes(56 * GiB, usage_over_limit, bytes),
            "valid over-limit memory counters were rejected");
    require(bytes == 0, "over-limit cgroup usage produced a positive budget");

    CgroupMemoryStat missing_stat{};
    bytes = 123;
    require(!cgroup_available_bytes(56 * GiB, missing_stat, bytes) && bytes == 0,
            "missing memory.stat counters did not fail closed");
}

// memory.stat text -> available bytes, with no /sys read.  A container's own reads sit on the active list, so the
// file total (active + inactive) is what counts as reclaimable.
void test_cgroup_memory_stat_text() {
    using namespace basalt::platform;
    constexpr uint64_t GiB = 1ull << 30;
    auto gib = [](uint64_t n) { return std::to_string(n * GiB); };
    CgroupMemoryStat stat;
    uint64_t bytes = 0;
    const uint64_t limit = 64 * GiB, current = 48 * GiB;

    // file present: mostly active pages (inactive alone would credit 2 GiB)
    require(parse_cgroup_memory_stat("anon 1\nfile " + gib(40) + "\ninactive_file " + gib(2) +
                                         "\nactive_file " + gib(38) + "\nfile_dirty 0\nfile_writeback 0\n",
                                     current, stat) && stat.file == 40 * GiB, "memory.stat with file was rejected");
    require(cgroup_available_bytes(limit, stat, bytes), "file present: available refused");
    require(bytes == (limit - (current - 40 * GiB)) - limit / 64, "active file pages were not counted reclaimable");

    // file missing: the inactive list alone
    require(parse_cgroup_memory_stat("inactive_file " + gib(2) + "\nfile_dirty 0\nfile_writeback 0\n", current, stat) &&
                stat.file == 0, "memory.stat without file was rejected");
    require(cgroup_available_bytes(limit, stat, bytes), "file missing: available refused");
    require(bytes == 17 * GiB, "file missing: wrong fallback to inactive_file");

    // dirty and writeback pages are not reclaimable
    require(parse_cgroup_memory_stat("file " + gib(40) + "\ninactive_file " + gib(10) + "\nfile_dirty " + gib(6) +
                                         "\nfile_writeback " + gib(2) + "\n", current, stat), "dirty text rejected");
    require(cgroup_available_bytes(limit, stat, bytes), "dirty: available refused");
    require(bytes == (limit - (current - 32 * GiB)) - limit / 64, "dirty/writeback pages counted reclaimable");

    // the margin never exceeds half of what is reclaimable
    require(parse_cgroup_memory_stat("file 640\ninactive_file 0\nfile_dirty 0\nfile_writeback 0\n", 1000, stat),
            "small text rejected");
    require(cgroup_available_bytes(64000, stat, bytes) && bytes == 64000 - 680, "margin exceeded half the reclaimable");

    // shared memory (pinned host buffers) is in `file` but never reclaimed
    require(parse_cgroup_memory_stat("file " + gib(40) + "\nshmem " + gib(30) + "\ninactive_file " + gib(2) +
                                         "\nfile_dirty 0\nfile_writeback 0\n", current, stat) && stat.shmem == 30 * GiB,
            "memory.stat with shmem was rejected");
    require(cgroup_available_bytes(limit, stat, bytes), "shmem: available refused");
    require(bytes == (limit - (current - 10 * GiB)) - limit / 64, "shared memory counted reclaimable");
    require(parse_cgroup_memory_stat("file " + gib(4) + "\nshmem " + gib(6) + "\ninactive_file " + gib(1) +
                                         "\nfile_dirty 0\nfile_writeback 0\n", current, stat) &&
                cgroup_available_bytes(limit, stat, bytes) && bytes == (limit - (current - 1 * GiB)) - 1 * GiB / 2,
            "shmem above file: the inactive list alone");
    // malformed text fails closed
    require(!parse_cgroup_memory_stat("inactive_file 1\nfile_dirty 0\n", current, stat), "missing writeback accepted");
    require(!parse_cgroup_memory_stat("file 1\nfile 2\ninactive_file 1\nfile_dirty 0\nfile_writeback 0\n", current, stat),
            "duplicate file accepted");
    require(!parse_cgroup_memory_stat("inactive_file x\n", current, stat), "non-numeric value accepted");
}

// The host RAM probe with fake /proc and cgroup trees: v2 (a limit, "max", a missing or malformed limit), v1
// (a limit, unlimited), and no cgroup line at all.
void test_host_memory() {
    using namespace basalt::platform;
    constexpr uint64_t GiB = 1ull << 30;
    HostMemory m;
    TempDirectory t;
    auto put = [&](const fs::path& rel, const std::string& text) {
        fs::create_directories((t.path / rel).parent_path());
        std::ofstream(t.path / rel) << text;
    };
    put("meminfo", "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\n");   // 100 GiB available
    const std::string mi = (t.path / "meminfo").string(), cg = (t.path / "cgroup").string(),
                      root = (t.path / "fs").string();
    auto probe = [&](const std::string& self) {
        put("cgroup", self);
        return host_available_memory(m, mi, cg, root);
    };
    // no cgroup line at all: MemAvailable alone
    require(probe("") && m.available == 100 * GiB && m.cgroup_limit == ~0ull &&
                m.host_available == 100 * GiB && m.host_pinnable == 100 * GiB && m.cgroup_available == ~0ull,
            "no cgroup: MemAvailable alone");
    // v2, a 48 GiB limit with 16 GiB charged, 4 GiB of it clean cache
    put("fs/cgroup.controllers", "memory\n");
    put("fs/box/memory.max", std::to_string(48 * GiB) + "\n");
    put("fs/box/memory.current", std::to_string(16 * GiB) + "\n");
    put("fs/box/memory.stat", "inactive_file " + std::to_string(4 * GiB) + "\nfile_dirty 0\nfile_writeback 0\n");
    require(probe("0::/box\n") && m.available == 36 * GiB - 48 * GiB / 64 && m.cgroup_limit == 48 * GiB &&
                m.host_available == 100 * GiB && m.host_pinnable == 100 * GiB && m.cgroup_available == m.available,
            "v2 limit");
    put("fs/box/memory.max", "max\n");
    require(probe("0::/box\n") && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "v2 max");
    put("fs/box/memory.max", "48G\n");
    require(!probe("0::/box\n"), "v2 malformed limit accepted");
    fs::remove(t.path / "fs/box/memory.max");
    require(probe("0::/box\n") && m.available == 100 * GiB && m.cgroup_limit == ~0ull,
            "v2 group without memory.max (no memory controller there): MemAvailable alone");
    // v1: the memory controller's group (a hybrid line list), a 32 GiB limit with 10 GiB used
    put("fs/memory/docker/abc/memory.limit_in_bytes", std::to_string(32 * GiB) + "\n");
    put("fs/memory/docker/abc/memory.usage_in_bytes", std::to_string(10 * GiB) + "\n");
    put("fs/memory/memory.limit_in_bytes", "9223372036854771712\n");   // the root: unlimited
    put("fs/memory/memory.usage_in_bytes", std::to_string(50 * GiB) + "\n");
    require(probe("12:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n1:name=systemd:/docker/abc\n") &&
            m.available == 22 * GiB && m.cgroup_limit == 32 * GiB, "v1 limit");
    put("fs/memory/docker/abc/memory.limit_in_bytes", "9223372036854771712\n");
    require(probe("4:memory:/docker/abc\n") && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "v1 unlimited");
    // v1 memory.stat: the clean inactive file cache counts as free, dirty and writeback pages do not
    put("fs/memory/docker/abc/memory.limit_in_bytes", std::to_string(32 * GiB) + "\n");
    put("fs/memory/docker/abc/memory.stat", "cache 1\ntotal_inactive_file " + std::to_string(6 * GiB) +
                                            "\ntotal_dirty " + std::to_string(1 * GiB) + "\ntotal_writeback " +
                                            std::to_string(1 * GiB) + "\n");
    require(probe("4:memory:/docker/abc\n") && m.available == 26 * GiB - 32 * GiB / 64 && m.cgroup_limit == 32 * GiB,
            "v1 page cache counted as used");
    // a v1 group not visible here, and no limit at the mount's root: MemAvailable alone
    require(probe("4:memory:/elsewhere\n") && m.available == 100 * GiB && m.cgroup_limit == ~0ull,
            "v1 group not mounted");
    // no /proc/self/cgroup at all: MemAvailable alone
    require(host_available_memory(m, mi, (t.path / "missing").string(), root) && m.available == 100 * GiB &&
                m.cgroup_limit == ~0ull, "no cgroup file");
    // CMA pageblocks cannot back a long-term pin: the larger of CmaTotal and CmaFree (reported even with CmaTotal 0)
    // leaves `pinnable`, never `available`; a cgroup room below that caps both
    require(probe("") && m.pinnable == 100 * GiB, "no CmaFree: pinnable is the available RAM");
    put("meminfo", "MemTotal: 134217728 kB\nMemFree: 94371840 kB\nMemAvailable: 104857600 kB\nCmaTotal: 0 kB\n"
                   "CmaFree: 13631488 kB\n");
    require(probe("") && m.available == 100 * GiB && m.pinnable == 87 * GiB, "CmaFree left out of pinnable");
    require(m.free == 90 * GiB && m.cma_free == 13 * GiB && m.cma_total == 0, "MemFree, CmaFree and CmaTotal read");
    put("fs/box/memory.max", "48G\n");
    require(!probe("0::/box\n") && m.free == 90 * GiB && m.cma_free == 13 * GiB,
            "a malformed cgroup file keeps the meminfo figures");
    put("fs/box/memory.max", std::to_string(48 * GiB) + "\n");   // the v2 group above, its limit back
    require(probe("0::/box\n") && m.available == 36 * GiB - 48 * GiB / 64 && m.pinnable == m.available &&
                m.host_available == 100 * GiB && m.host_pinnable == 87 * GiB && m.cgroup_available == m.available,
            "a cgroup room below the pinnable RAM caps it");
    put("fs/box/memory.max", std::to_string(112 * GiB) + "\n");   // a room between the pinnable and available RAM
    require(probe("0::/box\n") && m.available == 100 * GiB - 112 * GiB / 64 && m.pinnable == 87 * GiB &&
                m.host_pinnable == 87 * GiB && m.cgroup_available == m.available,
            "a cgroup room above the pinnable RAM keeps CmaFree out");
    // cgroup v2 ceiling with a large host reserve: MemAvailable 115 GiB, memory.max 72 GiB, memory.current 0.5 GiB
    put("meminfo", "MemTotal: 134217728 kB\nMemAvailable: 120586240 kB\n");
    put("fs/box/memory.max", std::to_string(72 * GiB) + "\n");
    put("fs/box/memory.current", std::to_string(GiB / 2) + "\n");
    put("fs/box/memory.stat", "inactive_file 0\nfile_dirty 0\nfile_writeback 0\n");
    require(probe("0::/box\n") && m.available == 72 * GiB - GiB / 2 && m.host_available == 115 * GiB &&
                m.host_pinnable == 115 * GiB && m.cgroup_available == 72 * GiB - GiB / 2 &&
                ram_usable(m, 32 * GiB, true) == 70 * GiB - GiB / 2 &&
                effective_ram_reserve(m, 32 * GiB, true) == 2 * GiB,
            "v2 cgroup reserve applies against host RAM rather than cgroup ceiling");
    put("meminfo", "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\nCmaTotal: 20971520 kB\nCmaFree: 2097152 kB\n");
    require(probe("") && m.available == 100 * GiB && m.pinnable == 80 * GiB,
            "the cache in CMA pageblocks counted as pinnable");
    put("meminfo", "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\nCmaFree: 125829120 kB\n");
    require(probe("") && m.available == 100 * GiB && m.pinnable == 0, "CmaFree above MemAvailable: nothing pinnable");
    // a pinned fill whose end leaves fewer free pages outside the CMA pageblocks than in them takes base pages
    HostMemory cma{100 * GiB, ~0ull, 87 * GiB, 100 * GiB, 13 * GiB};
    HostMemory cached{100 * GiB, ~0ull, 87 * GiB, 23 * GiB, 13 * GiB};   // most of the RAM is page cache
    HostMemory cma_cached{100 * GiB, ~0ull, 87 * GiB, 40 * GiB, 0, 13 * GiB};   // the CMA pageblocks hold cache
    HostMemory room_only{100 * GiB, ~0ull, 80 * GiB, 95 * GiB, 2 * GiB, 20 * GiB};   // only the pinnable room says so
    HostMemory small_cma{100 * GiB, ~0ull, 100 * GiB, 1 * GiB, 32ull << 20};      // a CMA area below the floor
    require(!basalt::core::pin_reaches_cma(60 * GiB, cma) && basalt::core::pin_reaches_cma(80 * GiB, cma) &&
                basalt::core::pin_reaches_cma(1 * GiB, cached) && basalt::core::pin_reaches_cma(30 * GiB, cma_cached) &&
                !basalt::core::pin_reaches_cma(20 * GiB, cma_cached) &&
                basalt::core::pin_reaches_cma(70 * GiB, room_only) &&
                !basalt::core::pin_reaches_cma(99 * GiB, small_cma) &&
                !basalt::core::pin_reaches_cma(99 * GiB, HostMemory{100 * GiB, ~0ull, 100 * GiB}),
            "pin_reaches_cma");
    put("meminfo", "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\n");
    // no MemAvailable: the RAM cannot be determined
    put("meminfo-old", "MemTotal: 134217728 kB\nMemFree: 1024 kB\n");
    require(!host_available_memory(m, (t.path / "meminfo-old").string(), cg, root), "no MemAvailable accepted");
    // the system's own files (empty paths): some RAM, and no container limit where the OS keeps no accounting file
    require(host_available_memory(m) && m.available > 0, "this machine's RAM");
    if (basalt::platform::meminfo_path().empty()) require(m.cgroup_limit == ~0ull, "no cgroup limit without cgroup files");
    // available_memory() is that same reading (in a memory-limited cgroup, the room under the limit, not MemAvailable);
    // the two reads are moments apart, so they agree within a GiB
    const uint64_t avail = available_memory();
    require(host_available_memory(m) && avail > 0 && avail <= m.available + GiB && m.available <= avail + GiB,
            "available_memory() is not the host reading");
    // ram_budget() and pinnable_memory() take the pinnable reading
    bool known = false;
    const uint64_t pinnable = pinnable_memory(), budget = ram_budget(&known), reserve = ram_reserve();
    const uint64_t want = pinnable > reserve ? pinnable - reserve : 0;
    require(host_available_memory(m) && pinnable <= m.pinnable + GiB && m.pinnable <= pinnable + GiB && known &&
                budget <= want + GiB && want <= budget + GiB,
            "ram_budget() or pinnable_memory() is not the pinnable reading");
    // ram_budget(.., false), for memory that is not pinned, takes the available reading
    const uint64_t unpinned = ram_budget(&known, false), plain = avail > reserve ? avail - reserve : 0;
    require(known && unpinned <= plain + GiB && plain <= unpinned + GiB,
            "ram_budget(pinned=false) is not the available reading");
}

// A container whose own cgroup namespace shows its group as the mount's root, while /proc/self/cgroup names the
// group by its host path (not visible here): the limit is read at the root.  The hybrid layout (v1 controllers plus a
// unified line) reads the v1 memory controller.
void test_host_memory_namespaced() {
    using namespace basalt::platform;
    constexpr uint64_t GiB = 1ull << 30;
    const std::string id = "/docker/4f3c2a";
    struct Tree {
        TempDirectory t;
        void put(const fs::path& rel, const std::string& text) {
            fs::create_directories((t.path / rel).parent_path());
            std::ofstream(t.path / rel) << text;
        }
        bool probe(HostMemory& m, const std::string& self) {
            put("meminfo", "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\n");   // 100 GiB available
            put("cgroup", self);
            return host_available_memory(m, (t.path / "meminfo").string(), (t.path / "cgroup").string(),
                                         (t.path / "fs").string());
        }
    };
    HostMemory m;
    {   // hybrid (the rented container's layout): v1 controllers, memory among them, and a unified line
        Tree h;
        h.put("fs/memory/memory.limit_in_bytes", std::to_string(64 * GiB) + "\n");
        h.put("fs/memory/memory.usage_in_bytes", std::to_string(20 * GiB) + "\n");
        h.put("fs/memory/memory.stat", "total_inactive_file " + std::to_string(8 * GiB) +
                                       "\ntotal_dirty 0\ntotal_writeback 0\n");
        h.put("fs/unified/cgroup.controllers", "\n");
        const std::string self = "12:pids:" + id + "\n11:cpu,cpuacct:" + id + "\n4:memory:" + id +
                                 "\n1:name=systemd:" + id + "\n0::" + id + "\n";
        require(h.probe(m, self) && m.available == 52 * GiB - 64 * GiB / 64 && m.cgroup_limit == 64 * GiB, "hybrid layout");
        // the same without a limit on the container: MemAvailable alone
        h.put("fs/memory/memory.limit_in_bytes", "9223372036854771712\n");
        require(h.probe(m, self) && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "hybrid, unlimited");
        // and without the v1 mount at all
        fs::remove_all(h.t.path / "fs/memory");
        require(h.probe(m, self) && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "hybrid, no v1 mount");
    }
    {   // pure v1, the group's path hidden: read at the memory mount's root
        Tree v1;
        v1.put("fs/memory/memory.limit_in_bytes", std::to_string(16 * GiB) + "\n");
        v1.put("fs/memory/memory.usage_in_bytes", std::to_string(4 * GiB) + "\n");
        require(v1.probe(m, "4:memory:" + id + "\n3:cpuset:" + id + "\n") && m.available == 12 * GiB &&
                    m.cgroup_limit == 16 * GiB, "v1, hidden path");
    }
    {   // pure v2, the group's path hidden: read at the mount's root
        Tree v2;
        v2.put("fs/cgroup.controllers", "cpu memory pids\n");
        v2.put("fs/memory.max", std::to_string(48 * GiB) + "\n");
        v2.put("fs/memory.current", std::to_string(16 * GiB) + "\n");
        v2.put("fs/memory.stat", "inactive_file " + std::to_string(4 * GiB) + "\nfile_dirty 0\nfile_writeback 0\n");
        require(v2.probe(m, "0::" + id + "\n") && m.available == 36 * GiB - 48 * GiB / 64 && m.cgroup_limit == 48 * GiB,
                "v2, hidden path");
        // the host's own root (no memory.max): MemAvailable alone
        fs::remove(v2.t.path / "fs/memory.max");
        require(v2.probe(m, "0::/\n") && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "v2, root group");
    }
    {   // no cgroup line at all
        Tree none;
        require(none.probe(m, "") && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "no cgroup line");
    }
}
