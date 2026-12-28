// tests/kernels/cpu/pool_shared_test.cpp - one pool, several drivers (the layer split's shared CPU budget).
//
// With a layer split the two cards' tiers join ONE ExpertPool (ExpertTierSpec::shared_pool): the CPU shares of both
// cards are driven at once, from different threads, and the pool's protocol holds one batch at a time.  This hammers
// one pool from four run_split_multi_native drivers and from three start/finish pairs (the decode window's pair,
// whose finish may land on another thread than its start), checks the >kMaxSplitMulti batch that ends inside start
// leaves the pool free again, and that a batch's outputs are the ones a lone run writes.  A watchdog turns a hang
// (a gate that was never given back) into a failure.  It also checks the tuning of a pool started with a low count:
// the schedule and the pick, then a pool whose start/finish pairs, or decode-marked run_split_multi_native calls, switch
// its active count while the outputs stay put.
//
//   pool_shared_test [seconds-per-driver]   (default 40 iterations per driver)
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/cpu/pool_balance.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;

constexpr int kWidth = 2560, kFF = 640, NJ = 4;

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 40;
    {   // the tuning's schedule and pick, no threads
        using P = cpu::ExpertPool;
        const int R = P::kTuneRuns;
        const int want_order[] = {3, 8, 8, 3};   // after the warm-up block, low and high in ABBA order
        bool ok = P::tune_count(0, 3, 8) == 8 && P::tune_count(R - 1, 3, 8) == 8 &&
                  P::tune_count(R * (1 + P::kTuneBlocks), 3, 8) == 0;
        for (int b = 0; b < P::kTuneBlocks; ++b)
            ok = ok && P::tune_count(R * (1 + b), 3, 8) == want_order[b % 4] && P::tune_count(R * (2 + b) - 1, 3, 8) == want_order[b % 4];
        ok = ok && P::tune_pick(3, 8, 1.0, 0.9) == 8;    // all the workers clearly faster
        ok = ok && P::tune_pick(3, 8, 0.9, 1.0) == 3;    // the fewer clearly faster
        ok = ok && P::tune_pick(3, 8, 1.0, 0.99) == 3;   // within the margin: the fewer
        ok = ok && P::tune_pick(3, 8, 1.0, 1.0) == 3;
        if (!ok) {
            std::printf("pool_shared_test: FAILED (tuning schedule or pick)\n");
            return 1;
        }
    }
    {   // L3-group worker balancing planner and YieldSpin, no threads
        auto count_groups = [](const std::vector<std::vector<int>>& plan, const std::vector<std::vector<int>>& want,
                               size_t prefix) {
            std::vector<int> counts(want.size(), 0);
            for (size_t i = 0; i < prefix; ++i) {
                bool matched = false;
                for (size_t g = 0; g < want.size(); ++g) {
                    if (plan[i] == want[g]) {
                        ++counts[g];
                        matched = true;
                        break;
                    }
                }
                if (!matched) return std::vector<int>{};
            }
            return counts;
        };
        bool ok = true;
        // 1. Two 8-core L3 groups (0..7, 8..15), 15 workers, host on 0 -> 7 on group 0, 8 on group 1, prefixes balanced
        const std::vector<std::vector<int>> l3_2 = {{0, 1, 2, 3, 4, 5, 6, 7}, {8, 9, 10, 11, 12, 13, 14, 15}};
        const std::vector<int> a16 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        const auto p15 = cpu::plan_l3_worker_groups(15, 0, l3_2, a16);
        ok = ok && p15.size() == 15;
        auto c15 = count_groups(p15, l3_2, 15);
        ok = ok && c15 == std::vector<int>{7, 8};
        for (size_t k = 1; k <= 15; ++k) {
            auto ck = count_groups(p15, l3_2, k);
            // Counting the unpinned host thread on group 0, total threads per L3 group stay within 1 at every prefix.
            ok = ok && ck.size() == 2 && std::abs((ck[0] + 1) - ck[1]) <= 1;
        }
        // 2. SMT sibling host CPU (64 in group 0) with primary-only allowed list -> still reserves slot on group 0
        const std::vector<std::vector<int>> l3_2_smt = {
            {0, 1, 2, 3, 4, 5, 6, 7, 64, 65, 66, 67, 68, 69, 70, 71},
            {8, 9, 10, 11, 12, 13, 14, 15, 72, 73, 74, 75, 76, 77, 78, 79},
        };
        const auto p15_smt = cpu::plan_l3_worker_groups(15, 64, l3_2_smt, a16);
        ok = ok && p15_smt.size() == 15 && count_groups(p15_smt, l3_2, 15) == std::vector<int>{7, 8};
        // 3. Eight 8-core L3 groups (63 workers, host on 0) -> 7 on group 0, 8 on groups 1..7
        std::vector<std::vector<int>> l3_8(8);
        std::vector<int> a64;
        for (int g = 0; g < 8; ++g)
            for (int c = 0; c < 8; ++c) {
                l3_8[(size_t) g].push_back(g * 8 + c);
                a64.push_back(g * 8 + c);
            }
        const auto p63 = cpu::plan_l3_worker_groups(63, 0, l3_8, a64);
        ok = ok && p63.size() == 63 && count_groups(p63, l3_8, 63) == std::vector<int>{7, 8, 8, 8, 8, 8, 8, 8};
        // 4. Asymmetric two L3 groups (4 + 8 cores, 11 workers, host on 0) -> 3 on group 0, 8 on group 1
        const std::vector<std::vector<int>> asym = {{0, 1, 2, 3}, {8, 9, 10, 11, 12, 13, 14, 15}};
        const std::vector<int> a12 = {0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15};
        const auto p11 = cpu::plan_l3_worker_groups(11, 0, asym, a12);
        ok = ok && p11.size() == 11 && count_groups(p11, asym, 11) == std::vector<int>{3, 8};
        // 5. Full physical core count (16 workers on 2x8 cores) -> 7 on group 0 (+ host), 9 on group 1;
        //    worker counts above physical cores return empty so SMT threads remain available.
        const auto p16 = cpu::plan_l3_worker_groups(16, 0, l3_2, a16);
        ok = ok && p16.size() == 16 && count_groups(p16, l3_2, 16) == std::vector<int>{7, 9};
        ok = ok && cpu::plan_l3_worker_groups(24, 0, l3_2, a16).empty();
        // 6. No-op guards: single L3, single-core group, cross-64 group, degenerate worker count
        ok = ok && cpu::plan_l3_worker_groups(7, 0, {{0, 1, 2, 3, 4, 5, 6, 7}}, {0, 1, 2, 3, 4, 5, 6, 7}).empty();
        ok = ok && cpu::plan_l3_worker_groups(8, 0, l3_2, {0, 8, 9, 10, 11, 12, 13, 14, 15}).empty();
        ok = ok && cpu::plan_l3_worker_groups(2, 0, l3_2, {0, 8}).empty();
        ok = ok && cpu::plan_l3_worker_groups(4, 62, {{62, 63, 64, 65}, {66, 67, 68, 69}},
                                              {62, 63, 64, 65, 66, 67, 68, 69}).empty();
        ok = ok && cpu::plan_l3_worker_groups(1, 0, l3_2, a16).empty();
        // 7. YieldSpin short and timed-yield iterations complete cleanly
        cpu::YieldSpin spin(std::chrono::microseconds(1));
        for (int i = 0; i < 256; ++i) spin();
        // 8. auto_pool_count: non-hybrid SMT auto-tuning, non-SMT, hybrid, quotas, explicit affinity
        {
            using A = cpu::PoolAffinity;
            auto eq = [](cpu::PoolCount c, int w, int lo) { return c.workers == w && c.low == lo; };
            ok = ok && eq(cpu::auto_pool_count(7, 8, 16, 0, false, 0.0, false, A::Auto), 11, 7);
            ok = ok && eq(cpu::auto_pool_count(5, 6, 12, 0, false, 0.0, false, A::Auto), 8, 5);
            ok = ok && eq(cpu::auto_pool_count(3, 4, 8, 0, false, 0.0, false, A::Auto), 5, 3);
            ok = ok && eq(cpu::auto_pool_count(2, 3, 6, 0, false, 0.0, false, A::Auto), 3, 2);
            ok = ok && eq(cpu::auto_pool_count(1, 2, 4, 0, false, 0.0, false, A::Auto), 1, 0);       // keeps >= 2 LPs free
            ok = ok && eq(cpu::auto_pool_count(0, 1, 2, 0, false, 0.0, false, A::Auto), 1, 0);       // 1C/2T
            ok = ok && eq(cpu::auto_pool_count(15, 16, 32, 0, false, 0.0, false, A::Auto), 23, 15);
            ok = ok && eq(cpu::auto_pool_count(63, 64, 128, 0, false, 0.0, false, A::Auto), 95, 63);
            ok = ok && eq(cpu::auto_pool_count(7, 8, 8, 0, false, 0.0, false, A::Auto), 7, 0);       // non-SMT
            ok = ok && eq(cpu::auto_pool_count(7, 8, 4, 0, false, 0.0, false, A::Auto), 7, 0);       // p_threads < p_cores
            ok = ok && eq(cpu::auto_pool_count(7, 8, 16, 0, false, 0.0, true, A::All), 7, 0);        // explicit affinity
            ok = ok && eq(cpu::auto_pool_count(7, 8, 16, 0, false, 6.0, false, A::Auto), 5, 0);      // tight quota
            ok = ok && eq(cpu::auto_pool_count(7, 8, 16, 0, false, 0.5, false, A::Auto), 1, 0);      // sub-core quota
            ok = ok && eq(cpu::auto_pool_count(7, 8, 16, 0, false, 8.5, false, A::Auto), 7, 0);      // fractional quota
            ok = ok && eq(cpu::auto_pool_count(7, 8, 16, 0, false, 9.0, false, A::Auto), 8, 7);      // +1 SMT quota
            ok = ok && eq(cpu::auto_pool_count(7, 8, 16, 0, false, 10.0, false, A::Auto), 9, 7);     // partial SMT quota
            ok = ok && eq(cpu::auto_pool_count(7, 8, 16, 0, false, -1.0, false, A::Auto), 11, 7);    // negative = unlimited
            ok = ok && eq(cpu::auto_pool_count(23, 8, 16, 16, true, 0.0, false, A::Auto), 23, 15);   // hybrid unchanged
            ok = ok && eq(cpu::auto_pool_count(23, 8, 16, 16, true, 0.0, true, A::PCores), 7, 0);
        }
        // 9. plan_l3_smt_worker_groups: 2x8C/16T CCDs, 23 workers / low 15 -> 0..14 keep physical CCD masks (7+8),
        //    15..22 balance across SMT siblings of the two CCDs (4+4).
        {
            const std::vector<std::vector<int>> l3_smt = {
                {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23},
                {8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31},
            };
            const std::vector<std::vector<int>> sib_groups = {
                {16, 17, 18, 19, 20, 21, 22, 23},
                {24, 25, 26, 27, 28, 29, 30, 31},
            };
            const auto psmt = cpu::plan_l3_smt_worker_groups(23, 15, 0, l3_smt, a16);
            ok = ok && psmt.size() == 23;
            ok = ok && count_groups(psmt, l3_2, 15) == std::vector<int>{7, 8};
            int s0 = 0, s1 = 0;
            for (size_t i = 15; i < psmt.size(); ++i) {
                if (psmt[i] == sib_groups[0]) ++s0;
                else if (psmt[i] == sib_groups[1]) ++s1;
                else ok = false;
            }
            ok = ok && s0 == 4 && s1 == 4;
            // Partial +1 SMT quota (n_workers == phys_allowed.size(), low = phys - 1): extra worker lands on SMT group
            const auto p16_smt = cpu::plan_l3_smt_worker_groups(16, 15, 0, l3_smt, a16);
            ok = ok && p16_smt.size() == 16;
            ok = ok && count_groups(p16_smt, l3_2, 15) == std::vector<int>{7, 8};
            ok = ok && (p16_smt[15] == sib_groups[0] || p16_smt[15] == sib_groups[1]);
            // host_cpu in group 1 reserves on group 1; host_cpu = -1 reserves on neither group
            ok = ok && count_groups(cpu::plan_l3_worker_groups(15, 8, l3_2, a16), l3_2, 15) == std::vector<int>{8, 7};
            ok = ok && count_groups(cpu::plan_l3_worker_groups(16, -1, l3_2, a16), l3_2, 16) == std::vector<int>{8, 8};
            // low_workers == 0 with n_workers > phys_allowed.size() returns empty (explicit oversubscription stays unpinned)
            ok = ok && cpu::plan_l3_smt_worker_groups(20, 0, 0, l3_smt, a16).empty();
            // Affinity-restricted 2-CCD subset keeps every mask within the allowed CPUs
            const std::vector<std::vector<int>> l3_aff = {{0, 1, 2, 3, 16, 17, 18, 19}, {8, 9, 10, 11, 24, 25, 26, 27}};
            const std::vector<int> phys_aff = {0, 1, 2, 3, 8, 9, 10, 11};
            const auto paff = cpu::plan_l3_smt_worker_groups(11, 7, 0, l3_aff, phys_aff);
            ok = ok && paff.size() == 11;
            ok = ok && count_groups(paff, {{0, 1, 2, 3}, {8, 9, 10, 11}}, 7) == std::vector<int>{3, 4};
            int a0 = 0, a1 = 0;
            for (size_t i = 7; i < paff.size(); ++i) {
                if (paff[i] == std::vector<int>{16, 17, 18, 19}) ++a0;
                else if (paff[i] == std::vector<int>{24, 25, 26, 27}) ++a1;
                else ok = false;
            }
            ok = ok && a0 == 2 && a1 == 2;
            // Single-L3 SMT still returns empty (workers stay unpinned)
            ok = ok && cpu::plan_l3_smt_worker_groups(11, 7, 0, {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}},
                                                      {0, 1, 2, 3, 4, 5, 6, 7}).empty();
        }
        if (!ok) {
            std::printf("pool_shared_test: FAILED (L3 worker balancing or YieldSpin)\n");
            return 1;
        }
    }
    if (!cpu::cpu_kernels_ok()) {
        std::printf("pool_shared_test SKIPPED: neither AVX2 nor NEON is available\n");
        return 77;
    }
    cpu::NativeFmt fmt;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_NL, kWidth, kFF, fmt, err)) {
        std::printf("pool_shared_test: native_fmt: %s\n", err.c_str());
        return 1;
    }
    std::vector<std::vector<uint8_t>> blobs(NJ);
    std::mt19937_64 brng(7);
    for (int e = 0; e < NJ; ++e) {
        std::vector<uint8_t>& b = blobs[(size_t) e];
        b.resize(fmt.bytes);
        for (auto& v : b) v = (uint8_t) brng();
        auto scales = [&](size_t off, size_t len, int type) {   // a small valid fp16 scale at each block start
            const size_t bs = ggml_type_size((ggml_type) type);
            for (size_t o = 0; o + bs <= len; o += bs) {
                const uint16_t d = (uint16_t) (0x2800 + (b[off + o] & 0xff));
                std::memcpy(b.data() + off + o, &d, 2);
            }
        };
        scales(0, 2 * fmt.up_off, fmt.gu_type);
        scales(fmt.down_off, fmt.bytes - fmt.down_off, fmt.d_type);
    }
    std::vector<float> x(kWidth, 0.25f);
    std::vector<uint8_t> nact((size_t) 2 * cpu::kNativeActBytes);
    for (int t = 0; t < 2; ++t) {
        for (int i = 0; i < kWidth; ++i) x[(size_t) i] = 0.25f * (float) ((i * (t + 3)) % 17 - 8);
        cpu::native_quant_act(fmt, x.data(), nact.data() + (size_t) t * cpu::kNativeActBytes);
    }
    // helper that binds a job array to a driver's own private output buffers so every driver verifies its own outputs
    // immediately after run/finish (catching any premature gate release or pend_tasks_ clobber)
    using Outs = std::vector<std::vector<float>>;
    auto alloc_outs = [&]() -> Outs { return Outs((size_t) NJ, std::vector<float>((size_t) 2 * kWidth, 0.f)); };
    auto make_jobs = [&](std::vector<cpu::ExpertJobMulti>& jobs, Outs& dst) {
        jobs.assign((size_t) NJ, cpu::ExpertJobMulti{});
        for (int e = 0; e < NJ; ++e) {
            cpu::ExpertJobMulti& j = jobs[(size_t) e];
            j.blob = blobs[(size_t) e].data();
            j.nt = 1 + (e & 1);
            for (int t = 0; t < j.nt; ++t) {
                j.nact[t] = nact.data() + (size_t) t * cpu::kNativeActBytes;
                j.out[t] = dst[(size_t) e].data() + (size_t) t * kWidth;
            }
        }
    };

    cpu::ExpertPool pool(8);
    std::printf("pool_shared_test: %d workers + host, %d iterations per driver\n", pool.workers(), iters);

    std::atomic<long long> beat{0};
    std::atomic<bool> finished{false};
    std::thread dog([&] {   // a batch that never returns is a hang, not a frozen test
        long long last = -1;
        auto since = std::chrono::steady_clock::now();
        while (!finished.load()) {
            const long long b = beat.load();
            if (b != last) { last = b; since = std::chrono::steady_clock::now(); }
            if (std::chrono::steady_clock::now() - since > std::chrono::seconds(30)) {
                std::printf("pool_shared_test: HANG (watchdog)\n");
                std::exit(2);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });

    // a lone run's outputs, for the per-iteration comparison on every driver
    Outs want = alloc_outs();
    {
        std::vector<cpu::ExpertJobMulti> jobs;
        make_jobs(jobs, want);
        pool.run_split_multi_native(fmt, jobs.data(), NJ);
    }

    std::atomic<int> done{0}, pairs{0}, bad{0};
    std::vector<std::thread> th;
    for (int d = 0; d < 4; ++d)
        th.emplace_back([&] {
            Outs my = alloc_outs();
            std::vector<cpu::ExpertJobMulti> jobs;
            make_jobs(jobs, my);
            for (int i = 0; i < iters; ++i) {
                for (auto& v : my) std::fill(v.begin(), v.end(), 0.f);
                pool.run_split_multi_native(fmt, jobs.data(), NJ);
                for (int e = 0; e < NJ; ++e)
                    if (my[(size_t) e] != want[(size_t) e]) bad.fetch_add(1);
                beat.fetch_add(1);
                done.fetch_add(1);
            }
        });
    for (int d = 0; d < 3; ++d)
        th.emplace_back([&] {
            Outs my = alloc_outs();
            std::vector<cpu::ExpertJobMulti> jobs;
            make_jobs(jobs, my);
            for (int i = 0; i < (std::max)(1, iters / 2); ++i) {
                for (auto& v : my) std::fill(v.begin(), v.end(), 0.f);
                const bool held = pool.start_split_multi_native(fmt, jobs.data(), NJ);   // the decode window's pair
                if (!held) bad.fetch_add(1);
                std::this_thread::sleep_for(std::chrono::microseconds(30));
                if (held) pool.finish_split_multi_native();
                for (int e = 0; e < NJ; ++e)
                    if (my[(size_t) e] != want[(size_t) e]) bad.fetch_add(1);
                beat.fetch_add(1);
                pairs.fetch_add(1);
            }
        });
    for (auto& t : th) t.join();
    std::printf("  %d batches and %d start/finish pairs through one pool\n", done.load(), pairs.load());

    // n == 0 and >kMaxSplitMulti batches do not leave the gate held; an unmatched finish is a no-op
    pool.finish_split_multi_native();
    if (pool.start_split_multi_native(fmt, nullptr, 0)) bad.fetch_add(1);
    {
        const int NBIG = cpu::ExpertPool::kMaxSplitMulti + 1;
        std::vector<cpu::ExpertJobMulti> big((size_t) NBIG);
        std::vector<std::vector<uint8_t>> bigblob((size_t) NBIG, std::vector<uint8_t>((size_t) fmt.bytes, 7));
        std::vector<std::vector<float>> bigout((size_t) NBIG, std::vector<float>((size_t) kWidth, 0.f));
        for (int e = 0; e < NBIG; ++e) {
            cpu::ExpertJobMulti& j = big[(size_t) e];
            j.blob = bigblob[(size_t) e].data();
            j.nt = 1;
            j.nact[0] = nact.data();
            j.out[0] = bigout[(size_t) e].data();
        }
        if (pool.start_split_multi_native(fmt, big.data(), NBIG)) bad.fetch_add(1);
        pool.finish_split_multi_native();
        pool.finish_split_multi_native();
    }

    {
        Outs my = alloc_outs();
        std::vector<cpu::ExpertJobMulti> jobs;
        make_jobs(jobs, my);
        pool.run_split_multi_native(fmt, jobs.data(), NJ);   // the gate is free: this would hang if it were not
        for (int e = 0; e < NJ; ++e)
            if (my[(size_t) e] != want[(size_t) e]) bad.fetch_add(1);
    }
    // a tuning pool, driven by start/finish pairs and by run_split_multi_native marked decode: the warm-up with every
    // worker, then the schedule's counts, and at the end one of the two; outputs as a lone run's.  Each decode run is
    // followed by an unmarked one (a prompt's batch), which must not move the schedule.
    for (const bool pairs : {true, false}) {
        cpu::ExpertPool tp(cpu::PoolCount{8, 3}, cpu::PoolAffinity::All);
        Outs my = alloc_outs();
        std::vector<cpu::ExpertJobMulti> jobs;
        make_jobs(jobs, my);
        const auto check = [&] {
            for (int e = 0; e < NJ; ++e)
                if (my[(size_t) e] != want[(size_t) e]) bad.fetch_add(1);
            for (auto& v : my) std::fill(v.begin(), v.end(), 0.f);
        };
        const int runs = cpu::ExpertPool::kTuneRuns * (1 + cpu::ExpertPool::kTuneBlocks);
        for (int r = 0; r < runs; ++r) {
            if (tp.active_workers() != cpu::ExpertPool::tune_count(r, 3, 8)) bad.fetch_add(1);
            if (!pairs) tp.run_split_multi_native(fmt, jobs.data(), NJ, /*decode=*/true);
            else if (tp.start_split_multi_native(fmt, jobs.data(), NJ)) tp.finish_split_multi_native();
            check();
            if (!pairs) {
                tp.run_split_multi_native(fmt, jobs.data(), NJ);
                check();
            }
            beat.fetch_add(1);
        }
        const int kept = tp.active_workers();
        if (kept != 3 && kept != 8) bad.fetch_add(1);
        std::printf("  tuning pool (%s) kept %d of 8 workers active\n", pairs ? "start/finish" : "run_split", kept);
    }
    {   // shared_tdp futex parking (100 us spin -> epoch_.wait): verify sleep/wake, start/finish, resize, and clean shutdown
        cpu::ExpertPool sp(4, cpu::PoolAffinity::All, /*shared_tdp=*/true);
        Outs my = alloc_outs();
        std::vector<cpu::ExpertJobMulti> jobs;
        make_jobs(jobs, my);
        const auto check = [&] {
            for (int e = 0; e < NJ; ++e)
                if (my[(size_t) e] != want[(size_t) e]) bad.fetch_add(1);
            for (auto& v : my) std::fill(v.begin(), v.end(), 0.f);
            beat.fetch_add(1);
        };
        std::this_thread::sleep_for(std::chrono::milliseconds(2));   // let workers park in epoch_.wait
        sp.run_split_multi_native(fmt, jobs.data(), NJ);
        check();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        if (sp.start_split_multi_native(fmt, jobs.data(), NJ)) sp.finish_split_multi_native();
        check();
        if (sp.set_active_workers(2) != 2) bad.fetch_add(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        sp.run_split_multi_native(fmt, jobs.data(), NJ);
        check();
        if (sp.set_active_workers(4) != 4) bad.fetch_add(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        if (sp.start_split_multi_native(fmt, jobs.data(), NJ)) sp.finish_split_multi_native();
        check();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));   // ~ExpertPool() must wake sleeping futex workers
    }
    finished.store(true);
    dog.join();
    std::printf("pool_shared_test: %s\n", bad.load() ? "FAILED (outputs differ)" : "ok");
    return bad.load() ? 1 : 0;
}
