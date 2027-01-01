// tests/program/auto_plan_test.cpp - the start-up picks: RAM sizes, CPU shapes, peer or not, given or left out.
#include "basalt/program/auto_plan.hpp"

#include <cstdio>

#include <string>

using namespace basalt::program;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)
#define CHECK_STR(got, want)                                                                         \
    do {                                                                                             \
        const std::string g_ = (got);                                                                \
        if (g_ != (want)) { std::printf("FAIL %s:%d: got \"%s\" want \"%s\"\n", __FILE__, __LINE__, g_.c_str(), want); ++g_fail; } \
    } while (0)

static constexpr uint64_t G = 1ull << 30;

// A complement of 60 GiB, 40 GiB with the peer's experts held only on the peer, and a 6 GiB floor.
static AutoInputs base(uint64_t ram_gib, bool peer) {
    AutoInputs in;
    in.ram_total = ram_gib * G;
    in.ram_available = ram_gib * G - 4 * G;
    in.vram_free = peer ? std::vector<uint64_t>{30 * G, 14 * G} : std::vector<uint64_t>{30 * G};
    in.peer = peer;
    in.serve = true;
    in.worker_cores = 15;
    in.complement_full = 60 * G;
    in.complement_peer_excl = 40 * G;
    in.floor_bytes = 6 * G;
    return in;
}

int main() {
    // Empty config: all four keys are auto, per RAM size.  A copy that leaves experts in the file also leaves the file
    // cache's minimum, 4 GiB with these small layers.
    {
        AutoPlan p = choose_auto(base(16, true));   // 12 avail - 6 floor - 4 file cache = 2 GiB
        CHECK(!p.peer_exclusive);
        CHECK_STR(auto_flags_line(p), "auto flags: peer-exclusive off, resident 2.0 GB, pool-affinity auto, pool-workers 15");
        p = choose_auto(base(32, true));            // 28 - 6 - 4 = 18
        CHECK(!p.peer_exclusive);
        CHECK_STR(auto_flags_line(p), "auto flags: peer-exclusive off, resident 18.0 GB, pool-affinity auto, pool-workers 15");
        p = choose_auto(base(64, true));            // 60 - 6 = 54: below the full 60, above the exclusive 40
        CHECK(p.peer_exclusive);
        CHECK_STR(auto_flags_line(p), "auto flags: peer-exclusive on, resident 40.0 GB, pool-affinity auto, pool-workers 15");
        p = choose_auto(base(128, true));           // everything fits
        CHECK(!p.peer_exclusive);
        CHECK_STR(auto_flags_line(p), "auto flags: peer-exclusive off, resident 60.0 GB, pool-affinity auto, pool-workers 15");
    }
    // No peer card, no serving mode, or exclusive that still leaves reads: stays off.
    {
        AutoPlan p = choose_auto(base(64, false));
        CHECK(!p.peer_exclusive);
        CHECK(p.resident_gb == 50.0);               // 60 - 6 - 4: the rest is read from the file
        AutoInputs in = base(64, true);
        in.serve = false;
        CHECK(!choose_auto(in).peer_exclusive);
        in = base(64, true);
        in.complement_peer_excl = 55 * G;
        CHECK(!choose_auto(in).peer_exclusive);
    }
    // A guest exposing one class and one CPU per core. Explicit settings bypass tuning.
    {
        AutoInputs in = base(128, false);
        in.cpus = 12; in.p_cores = 12; in.worker_cores = 11;
        in.guest_topology = true;
        CHECK(choose_auto(in).pool_workers_low == 0);
        in.cpus = 13; in.p_cores = 13; in.worker_cores = 12;
        CHECK(choose_auto(in).pool_workers_low == 8);
        in.cpus = 20; in.p_cores = 20; in.worker_cores = 19;
        in.guest_topology = false;
        CHECK(choose_auto(in).pool_workers_low == 0);
        in.guest_topology = true;
        in.cpu_quota = 24;
        CHECK(choose_auto(in).pool_workers == 19 && choose_auto(in).pool_workers_low == 12);
        in.cpu_quota = 10;
        CHECK(choose_auto(in).pool_workers == 9 && choose_auto(in).pool_workers_low == 0);
        in.cpu_quota = 0; in.cpus = 40;
        in.p_threads = 40;
        CHECK(choose_auto(in).pool_workers == 29 && choose_auto(in).pool_workers_low == 19);
        in.p_threads = 0;
        CHECK(choose_auto(in).pool_workers_low == 0);
        in.cpus = 20; in.given.pool_workers = true; in.given.pool_workers_value = 16;
        CHECK(choose_auto(in).pool_workers == 16 && choose_auto(in).pool_workers_low == 0);
        in.given.pool_workers = false; in.given.pool_affinity = true;
        for (auto affinity : {AutoAffinity::PCores, AutoAffinity::All, AutoAffinity::Auto}) {
            in.given.pool_affinity_value = affinity;
            CHECK(choose_auto(in).pool_workers_low == 0);
        }
    }
    // CPU shapes.
    {
        AutoInputs in = base(128, false);
        in.hybrid = true; in.p_cores = 8; in.e_cores = 16; in.worker_cores = 23;
        CHECK(choose_auto(in).pool_workers == 23);   // auto affinity: P-cores - 1, plus the E-cores
        CHECK(choose_auto(in).pool_workers_low == 15);   // measured against P-cores - 1 plus half the E-cores
        in.cpus = 32;
        CHECK(choose_auto(in).pool_workers == 23 && choose_auto(in).pool_workers_low == 15);   // SMT siblings leave CPUs free
        in.cpus = 24;
        CHECK(choose_auto(in).pool_workers == 20 && choose_auto(in).pool_workers_low == 15);   // none: an eighth stays free beside the host
        in.given.pool_affinity = true; in.given.pool_affinity_value = AutoAffinity::All;
        CHECK(choose_auto(in).pool_workers == 23 && choose_auto(in).pool_workers_low == 0);   // a given affinity: no measuring
        in.given.pool_affinity_value = AutoAffinity::PCores;
        CHECK(choose_auto(in).pool_workers == 7);
        in = base(128, false);
        in.p_cores = 8; in.e_cores = 0; in.worker_cores = 7;
        CHECK(choose_auto(in).pool_workers == 7 && choose_auto(in).pool_workers_low == 0);   // plain CPU: every worker core
        in.p_threads = 16;   // non-hybrid SMT: auto-tune physical (7) vs +50% SMT (11)
        CHECK(choose_auto(in).pool_workers == 11 && choose_auto(in).pool_workers_low == 7);
        in.cpu_quota = 10.0;
        CHECK(choose_auto(in).pool_workers == 9 && choose_auto(in).pool_workers_low == 7);
        in.cpu_quota = 6.0;
        CHECK(choose_auto(in).pool_workers == 5 && choose_auto(in).pool_workers_low == 0);
        in.cpu_quota = 0.0;
        in.given.pool_affinity = true; in.given.pool_affinity_value = AutoAffinity::All;
        CHECK(choose_auto(in).pool_workers == 7 && choose_auto(in).pool_workers_low == 0);   // explicit affinity disables SMT tuning
        in.given.pool_affinity = false;
        in.p_threads = 0;
        in.cpu_quota = 4.5;
        CHECK(choose_auto(in).pool_workers == 3);   // quota fit
        in.cpu_quota = 1.0;
        CHECK(choose_auto(in).pool_workers == 1);
        in.cpu_quota = 16.0;
        CHECK(choose_auto(in).pool_workers == 7);   // a quota above the cores does not bind
        in = base(128, false);
        in.hybrid = true; in.p_cores = 8; in.e_cores = 16; in.worker_cores = 23;
        in.cpu_quota = 5.0;
        CHECK(choose_auto(in).pool_workers == 4 && choose_auto(in).pool_workers_low == 0);   // hybrid: the quota fit caps both counts
        in.given.pool_affinity = true; in.given.pool_affinity_value = AutoAffinity::All;
        CHECK(choose_auto(in).pool_workers == 4);   // and the all-cores count
        CHECK(auto_pool_workers(in, AutoAffinity::PCores) == 4);
        in.cpu_quota = 0;
        CHECK(auto_pool_workers(in, AutoAffinity::All) == 23 && auto_pool_workers(in, AutoAffinity::Auto) == 23);
        CHECK(auto_pool_workers(in, AutoAffinity::PCores) == 7);
        in.p_cores = 6; in.e_cores = 4; in.worker_cores = 9; in.cpus = 16;
        CHECK(auto_pool_workers(in, AutoAffinity::Auto) == 9);   // 5 P-cores and the 4 E-cores
        in.cpus = 10; in.given.pool_affinity = false;
        CHECK(choose_auto(in).pool_workers == 7 && choose_auto(in).pool_workers_low == 0);   // no SMT: half the E-cores, no measuring
        in.p_cores = 1; in.e_cores = 6; in.worker_cores = 6; in.cpus = 7;
        CHECK(choose_auto(in).pool_workers == 4 && choose_auto(in).pool_workers_low == 0);   // the low count is never cut
        in.p_cores = 1; in.e_cores = 8; in.worker_cores = 8; in.cpus = 0;
        CHECK(auto_pool_workers(in, AutoAffinity::Auto) == 8);   // one P-core, the host's: the E-cores alone
    }
    // Each setting given: it is kept, marked Given, and left out of the line.
    {
        AutoInputs in = base(64, true);
        in.given.peer_exclusive = true; in.given.peer_exclusive_value = false;
        AutoPlan p = choose_auto(in);
        CHECK(!p.peer_exclusive && p.peer_exclusive_src == AutoSource::Given);
        CHECK(p.resident_gb == 50.0);
        CHECK_STR(auto_flags_line(p), "auto flags: resident 50.0 GB, pool-affinity auto, pool-workers 15");

        in = base(64, true);
        in.given.resident = true; in.given.resident_gb = 12.5;
        p = choose_auto(in);
        CHECK(p.resident_gb == 12.5 && p.resident_src == AutoSource::Given && p.peer_exclusive);
        CHECK_STR(auto_flags_line(p), "auto flags: peer-exclusive on, pool-affinity auto, pool-workers 15");

        in = base(64, true);
        in.given.pool_affinity = true; in.given.pool_affinity_value = AutoAffinity::PCores;
        p = choose_auto(in);
        CHECK(p.pool_affinity == AutoAffinity::PCores && p.pool_affinity_src == AutoSource::Given);
        CHECK_STR(auto_flags_line(p), "auto flags: peer-exclusive on, resident 40.0 GB, pool-workers 15");

        in = base(64, true);
        in.given.pool_workers = true; in.given.pool_workers_value = 8;
        p = choose_auto(in);
        CHECK(p.pool_workers == 8 && p.pool_workers_src == AutoSource::Given && p.pool_workers_low == 0);
        CHECK_STR(auto_flags_line(p), "auto flags: peer-exclusive on, resident 40.0 GB, pool-affinity auto");

        // Everything given: no line.
        in = base(64, true);
        in.given = {true, true, true, true, true, 20.0, AutoAffinity::All, 12};
        p = choose_auto(in);
        CHECK_STR(auto_flags_line(p), "");
        CHECK(p.peer_exclusive && p.resident_gb == 20.0 && p.pool_affinity == AutoAffinity::All && p.pool_workers == 12);
    }
    // Floor above the available RAM: nothing resident, no underflow.
    {
        AutoInputs in = base(16, false);
        in.floor_bytes = 100 * G;
        CHECK(choose_auto(in).resident_gb == 0.0);
    }
    // The optional copies (lent slots, spares) never decide whether the complement fits.
    {
        AutoInputs in = base(128, true);
        in.complement_full = 40 * G; in.complement_peer_excl = 30 * G;
        in.extra_full = 25 * G; in.extra_peer_excl = 25 * G;
        in.ram_available = 52 * G;                  // 46 beside the 6 GiB floor: the bare 40 fits, 65 does not
        AutoPlan p = choose_auto(in);
        CHECK(!p.peer_exclusive);                   // the peer's experts keep their RAM copy
        CHECK(p.resident_bytes == 46 * G);          // the optional copies take what is left
        in.extra_full = 0;
        CHECK(choose_auto(in).resident_bytes == 40 * G);
    }
    // Experts on the file: the copy leaves the floor free whatever is left to the file.
    {
        AutoInputs in = base(128, false);
        in.complement_full = 217 * G / 10;          // 21.7 GiB
        in.extra_full = 49 * G / 10;
        in.floor_bytes = 9 * G;
        in.ram_available = 334 * G / 10;            // the bare complement fits beside the 9 GiB floor
        AutoPlan p = choose_auto(in);
        CHECK(p.resident_bytes == in.ram_available - 9 * G);
        CHECK(p.resident_bytes > in.complement_full);
        in.ram_available = 28 * G;                  // it does not: the rest is read from the file, beside its cache
        p = choose_auto(in);                        // 2.7 GiB short: the cache keeps that, not its 4 GiB minimum
        CHECK(p.resident_bytes == 19 * G - (in.complement_full - 19 * G) && p.resident_bytes < in.complement_full);
        in.ram_available = 8 * G;                   // little RAM: no negative copy
        CHECK(choose_auto(in).resident_bytes == 0);
    }
    // The file cache's floor: a complement that does not fit leaves it free beside the floor for the experts read from
    // the file, and one that fits is not cut.
    {
        AutoInputs in = base(64, false);            // 60 available, 6 floor, a 60 GiB complement
        in.file_cache = basalt::core::FileCache{G, 3 * G};
        AutoPlan p = choose_auto(in);
        CHECK(p.resident_bytes == 50 * G);          // 60 - 6 - the 4 GiB minimum (3 + two layers' sixth)
        in.file_cache = basalt::core::FileCache{8 * G, 3 * G};
        p = choose_auto(in);                        // 3 + 2 x 8 x (60 - room) / 60: the floor iterates down to about 6.3 GiB
        CHECK(p.resident_bytes < 50 * G && p.resident_bytes > 47 * G);
        in = base(128, false);                      // everything fits: the copy is not cut
        in.file_cache = basalt::core::FileCache{8 * G, 3 * G};
        CHECK(choose_auto(in).resident_bytes == 60 * G);
    }
    if (g_fail) { std::printf("auto_plan_test: %d failures\n", g_fail); return 1; }
    std::printf("auto_plan_test: ok\n");
    return 0;
}
