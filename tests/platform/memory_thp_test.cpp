// tests/platform/memory_thp_test.cpp - the transparent-hugepage, collapse and working-set ledger cases of
// platform_memory_test (CPU only, no GPU, no model).
#include "memory_test_fixture.hpp"

#include "basalt/platform/clock.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/working_set.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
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
        uint64_t overlap_kb = 0;
        while (std::getline(sm, line)) {
            unsigned long long lo = 0, hi = 0;
            if (std::sscanf(line.c_str(), "%llx-%llx ", &lo, &hi) == 2) {
                // The aligned allocation can cross mappings. Count each overlapping mapping once,
                // limited to the part of the buffer it covers.
                const uintptr_t first = std::max((uintptr_t) buf, (uintptr_t) lo);
                const uintptr_t last = std::min((uintptr_t) buf + kBytes, (uintptr_t) hi);
                overlap_kb = last > first ? (last - first) / 1024 : 0;
            } else if (overlap_kb && line.rfind("AnonHugePages:", 0) == 0) {
                huge_kb += std::min<uint64_t>(overlap_kb, std::strtoull(line.c_str() + 14, nullptr, 10));
            }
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

// The working-set minimum as regions are locked and released in any order: it follows the bytes held now.
int working_set_ledger_cases() {
    using basalt::platform::WorkingSetLedger;
    constexpr uint64_t MiB = uint64_t(1) << 20, GiB = uint64_t(1) << 30, slack = WorkingSetLedger::kSlack;
    int fail = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) { std::printf("working-set ledger: %s   <-- WRONG\n", what); fail = 1; }
    };
    const uint64_t base = 64 * MiB;
    {   // regions held and released in a different order
        WorkingSetLedger l(base);
        check(l.minimum() == base && l.held() == 0, "a fresh ledger leaves the process minimum alone");
        check(l.hold(17 * GiB) && l.minimum() == base + 17 * GiB + slack, "the first region raises the minimum with slack");
        check(l.hold(10 * GiB) && l.minimum() == base + 27 * GiB + slack, "a second adds its own bytes, not another slack");
        check(l.hold(4 * GiB) && l.minimum() == base + 31 * GiB + slack, "a third the same");
        check(l.release(17 * GiB) && l.minimum() == base + 14 * GiB + slack, "the first, released last-but-not-least, gives its room back");
        check(l.release(4 * GiB) && l.minimum() == base + 10 * GiB + slack, "the third");
        check(l.release(10 * GiB) && l.minimum() == base && l.held() == 0, "the last restores the process's own minimum");
    }
    {   // a region locked and released again and again, as a parked conversation is, stays inside the band
        WorkingSetLedger l(base);
        l.hold(20 * GiB);
        const uint64_t steady = l.minimum();
        int changes = 0;
        for (int i = 0; i < 1000; ++i) {
            changes += l.hold(128 * MiB);
            changes += l.release(128 * MiB);
            check(l.minimum() == steady, "the minimum does not move for a park inside the slack");
        }
        check(changes == 0 && l.held() == 20 * GiB, "no change is asked for, and nothing is left held");
        for (int i = 0; i < 1000; ++i) {   // many ranges of one park, then all of them released
            for (int r = 0; r < 100; ++r) l.hold(2 * MiB);
            for (int r = 0; r < 100; ++r) l.release(2 * MiB);
        }
        check(l.held() == 20 * GiB && l.minimum() <= base + l.held() + 2 * slack, "the minimum stays within the band over many parks");
    }
    {   // a park larger than the slack raises the minimum once and gives it back when released
        WorkingSetLedger l(base);
        l.hold(1 * GiB);
        const uint64_t before = l.minimum();
        check(l.hold(8 * GiB) && l.minimum() == base + 9 * GiB + slack, "a large park raises the minimum");
        check(l.release(8 * GiB) && l.minimum() == before, "and releasing it lowers the minimum to where it was");
    }
    {   // a small lock in a large process, followed by growth and the last unlock
        WorkingSetLedger l(base);
        check(l.hold(MiB), "raise for a small region");
        check(l.soft_maximum(base, 16 * GiB) == 16 * GiB + slack, "a hold leaves resident pages alone");
        check(l.soft_maximum(base, MiB) == l.minimum() + slack, "a small process leaves room above the minimum");
        check(l.soft_maximum(32 * GiB, 16 * GiB) == 32 * GiB, "keep a larger original maximum");
        check(l.release(MiB) && l.minimum() == base, "restore the minimum after a small region");
        check(l.soft_maximum(base, 20 * GiB) == 20 * GiB + slack, "release uses the new resident size");
        check(l.soft_maximum(base, UINT64_MAX - MiB) == UINT64_MAX, "adding slack does not wrap");
    }
    {   // over-release is clamped; a refused raise leaves the old minimum in force and is retried by the next hold
        WorkingSetLedger l(base);
        l.hold(1 * GiB);
        check(l.release(5 * GiB) && l.held() == 0 && l.minimum() == base, "releasing more than is held releases what is");
        const uint64_t prev = l.minimum();
        l.hold(2 * GiB);
        l.refused(prev);
        check(l.minimum() == prev && l.held() == 2 * GiB, "a refused minimum stays at what was in force");
        check(l.hold(1 * MiB) && l.minimum() == base + 2 * GiB + 1 * MiB + slack, "the next hold asks again");
    }
    {
        WorkingSetLedger l(base);
        const uint64_t fill = slack - 16 * MiB;
        l.hold(1 * GiB);
        check(l.hold(fill) && l.minimum() == base + 1 * GiB + fill + slack,
              "a hold leaving 16 MiB above the held bytes still raises the minimum");
    }
    std::printf("working-set ledger: %s\n", fail ? "FAILED" : "OK");
    return fail;
}
}  // namespace memory_test
