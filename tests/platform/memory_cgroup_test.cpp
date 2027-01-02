// Host and cgroup memory limits with injected meminfo, ARC and cgroup readings.
#include "basalt/platform/memory.hpp"

#include "memory_test_fixture.hpp"

#include "basalt/platform/clock.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace memory_test {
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
#if defined(__linux__)
        const auto sibling = v1 ? root / "memory-other" : dir / "v2-other";
        fs::create_directory(sibling);
        set_limit(sibling, 13);
        std::ofstream(dir / "self") << (v1 ? "5:memory:/../memory-other" : "0::/../v2-other") << "\n";
        HostMemory outside;
        check(v1 ? "v1 outside namespace" : "v2 outside namespace",
              host_available_memory(outside, (dir / "meminfo").string(), (dir / "self").string(), root.string()) &&
                  ram_usable(outside, gib(32)) == gib(58));
        // An overlong component makes stat fail with ENAMETOOLONG. The visible root still limits the process.
        std::ofstream(dir / "self") << (v1 ? "5:memory:/" : "0::/") << std::string(4096, 'x') << "\n";
        HostMemory fallback;
        check(v1 ? "v1 lookup error" : "v2 lookup error",
              host_available_memory(fallback, (dir / "meminfo").string(), (dir / "self").string(), root.string()) &&
                  ram_usable(fallback, gib(32)) == gib(58));
#endif
    }
    // The ZFS cache gives back its evictable buffers down to its minimum size, and MemAvailable leaves them out.
    {
        const auto arc = [](double size, double data, double meta) {
            return "13 1 0x01 6 1632 1 2\nname type data\nsize 4 " + std::to_string(gib(size)) + "\nc_min 4 " +
                   std::to_string(gib(4)) + "\nmru_evictable_data 4 " + std::to_string(gib(data)) +
                   "\nmru_evictable_metadata 4 " + std::to_string(gib(meta)) +
                   "\nmfu_evictable_data 4 0\nmfu_evictable_metadata 4 0\n";
        };
        const std::string stats = arc(26, 12, 2);
        check("ARC: the evictable buffers", arc_evictable_bytes(stats) == gib(14));
        check("ARC: never below its minimum", arc_evictable_bytes(arc(16, 13, 1)) == gib(12));
        check("ARC: smaller than its minimum", arc_evictable_bytes(arc(3, 2, 1)) == 0);
        check("ARC: no counters, or one missing",
              arc_evictable_bytes("") == 0 && arc_evictable_bytes(stats.substr(0, stats.rfind("mfu"))) == 0);
        std::ofstream(dir / "arcstats") << stats;
        const std::string mi = (dir / "meminfo").string(), self = (dir / "none").string(), at = (dir / "arcstats").string();
        HostMemory m;
        check("ARC: added to MemAvailable", host_available_memory(m, mi, self, dir.string(), at) && m.available == gib(114) &&
                                                m.host_available == gib(114) && m.pinnable == gib(114));
        check("ARC: a given meminfo does not read this machine's",
              host_available_memory(m, mi, self, dir.string()) && m.available == gib(100));
        const auto box = dir / "box";
        fs::create_directories(box);
        std::ofstream(dir / "self") << "0::/box\n";
        std::ofstream(box / "memory.max") << gib(48);
        std::ofstream(box / "memory.current") << gib(8);
        std::ofstream(box / "memory.stat") << "inactive_file 0\nfile_dirty 0\nfile_writeback 0\n";
        check("ARC: a cgroup's room still caps it", host_available_memory(m, mi, (dir / "self").string(), dir.string(), at) &&
                                                        m.available == gib(40) && m.host_available == gib(114));
        // Load-check diagnostics: include cgroup limit, current and file cache when a cgroup binds, omit when host binds.
        const auto scope = dir / "tight.scope";
        fs::create_directories(scope);
        std::ofstream(dir / "self_scope") << "0::/tight.scope\n";
        std::ofstream(scope / "memory.max") << gib(4);
        std::ofstream(scope / "memory.current") << gib(3.5);
        std::ofstream(scope / "memory.stat")
            << "file " << gib(0.5) << "\nshmem " << gib(0.25) << "\ninactive_file " << gib(0.25)
            << "\nfile_dirty 0\nfile_writeback 0\n";
        RamLoadCheck cg_check;
        const bool cg_ok = ram_load_check_sample(gib(1), cg_check, mi, (dir / "self_scope").string(), dir.string());
        const std::string cg_msg = ram_load_check_message(cg_check, gib(1));
        check("load check: cgroup-v2 records limit/current/file",
              cg_ok && cg_check.source == "cgroup-v2" && cg_check.leaf && cg_check.cgroup_limit == gib(4) &&
                  cg_check.cgroup_current == gib(3.5) && cg_check.cgroup_file == gib(0.5) &&
                  cg_msg.find("limit 4096 MiB, current 3584 MiB, file 512 MiB") != std::string::npos &&
                  cg_msg.find("102400 MiB on host, 1024 MiB required, 1024 MiB reserve") != std::string::npos);
        RamLoadCheck host_check;
        const bool host_ok = ram_load_check_sample(gib(200), host_check, mi, self, dir.string());
        const std::string host_msg = ram_load_check_message(host_check, gib(2));
        check("load check: host-limited omits cgroup counters",
              host_ok && host_check.cgroup_limit == 0 &&
                  host_msg == "RAM load check: 102400 MiB available (MemAvailable), 102400 MiB on host, "
                              "204800 MiB required, 2048 MiB reserve");

        // Linux KHO MIGRATE_CMA (/proc/zoneinfo fallback when CmaTotal == 0, #4885).
        const uint64_t kho_4k_bytes = (206848ull + 1458688ull) * 4096ull;
        check("zoneinfo parser sums per-zone cma pages and ignores nr_free_cma",
              zoneinfo_cma_bytes_from_text("Node 0, zone DMA32\n  cma 206848\n  nr_free_cma 999\nNode 0, zone Normal\n  cma 1458688\n",
                                           4096ull) == kho_4k_bytes &&
                  zoneinfo_cma_bytes_from_text("Node 0, zone Normal\n  cma 0\n", 4096ull) == 0 &&
                  zoneinfo_cma_bytes_from_text("Node 0, zone Normal\n  cma 100\n", 0ull) == 0 &&
                  zoneinfo_cma_bytes_from_text("Node 0, zone Normal\n  cma -5\n  cma +10\n  cma 12x\n  cma 4\n",
                                               4096ull) == 4ull * 4096ull);
        // Scale synthetic page counts by the host's page size so the file test passes on both 4 KiB and 64 KiB kernels.
        const std::string zi_one = (dir / "zoneinfo_one").string();
        std::ofstream(zi_one) << "Node 0, zone Normal\n        cma      1\n";
        const uint64_t host_page = zoneinfo_cma_bytes(zi_one);
        std::ofstream(zi_one) << "Node 0, zone Normal\n        cma      2\n";
        check("explicit zoneinfo is read on each sample", zoneinfo_cma_bytes(zi_one) == 2 * host_page);
        const uint64_t dma32_pages = host_page > 0 ? gib(1) / host_page : 0;
        const uint64_t normal_pages = host_page > 0 ? gib(5) / host_page : 0;
        const uint64_t kho_bytes = (dma32_pages + normal_pages) * host_page;
        const std::string zi_kho = (dir / "zoneinfo_kho").string();
        std::ofstream(zi_kho)
            << "Node 0, zone      DMA\n        present  3998\n        cma      0\n"
            << "Node 0, zone    DMA32\n        present  348911\n        cma      " << dma32_pages << "\n"
            << "Node 0, zone   Normal\n        present  49807360\n        nr_free_cma 7168\n        cma      "
            << normal_pages << "\n"
            << "Node 0, zone  Movable\n        present  0\n        cma      0\n";
        // Warm page cache shrinks CmaFree to 28 MiB while CmaTotal stays 0: zoneinfo keeps pinnable stable.
        const std::string mi_kho = (dir / "meminfo_kho").string();
        std::ofstream(mi_kho) << "MemTotal: 47185920 kB\nMemFree: 20971520 kB\nMemAvailable: 41943040 kB\n"
                              << "CmaTotal: 0 kB\nCmaFree: 28672 kB\n";
        check("KHO CmaTotal=0 + small CmaFree falls back to /proc/zoneinfo and marks cma_unaccounted",
              host_page >= 4096ull && kho_bytes == gib(6) &&
                  host_available_memory(m, mi_kho, self, dir.string(), "", zi_kho) &&
                  m.cma_total == kho_bytes && m.cma_free == 28ull * 1024 * 1024 && m.cma_unaccounted &&
                  m.pinnable == gib(34) && m.host_pinnable == gib(34));
        // Normal kernel CMA (CmaTotal > 0): meminfo wins and cma_unaccounted stays false.
        const std::string mi_cma = (dir / "meminfo_cma").string();
        std::ofstream(mi_cma) << "MemTotal: 47185920 kB\nMemFree: 20971520 kB\nMemAvailable: 41943040 kB\n"
                              << "CmaTotal: 4194304 kB\nCmaFree: 1048576 kB\n";
        check("normal CmaTotal>0 does not mark cma_unaccounted",
              host_available_memory(m, mi_cma, self, dir.string(), "", zi_kho) &&
                  m.cma_total == gib(4) && !m.cma_unaccounted && m.pinnable == gib(36));
        // Zero CMA everywhere: cma_total == 0, cma_unaccounted == false.
        const std::string zi_zero = (dir / "zoneinfo_zero").string();
        std::ofstream(zi_zero) << "Node 0, zone Normal\n        cma      0\n";
        const std::string mi_zero = (dir / "meminfo_zero").string();
        std::ofstream(mi_zero) << "MemTotal: 47185920 kB\nMemAvailable: 41943040 kB\nCmaTotal: 0 kB\nCmaFree: 0 kB\n";
        check("zero CMA in meminfo and zoneinfo stays clean",
              host_available_memory(m, mi_zero, self, dir.string(), "", zi_zero) &&
                  m.cma_total == 0 && !m.cma_unaccounted && m.pinnable == gib(40));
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
}  // namespace memory_test
