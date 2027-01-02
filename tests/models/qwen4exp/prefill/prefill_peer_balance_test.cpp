// CPU-only unit tests for qwen4exp per-layer peer prefill load balancing (`peer_balance.hpp`).
#include "models/qwen4exp/prefill/peer_balance.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

using basalt::prefill::detail::PeerCand;
using basalt::prefill::detail::PeerDecision;
using basalt::prefill::detail::PeerRates;
using basalt::prefill::detail::analytical_peer_rates;
using basalt::prefill::detail::balance_peer_layer;
using basalt::prefill::detail::peer_pad_fp4_rows;

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_empty_and_invalid() {
    const PeerRates r = analytical_peer_rates(28e9, 4e11, 1.8e12, 26e9, 3.2e11, 1.0e12, true, true, 2048, 512, 1'800'000);
    check(r.valid(), "analytical_peer_rates must produce valid rates");
    check(peer_pad_fp4_rows(0) == 0 && peer_pad_fp4_rows(1) == 64 && peer_pad_fp4_rows(64) == 64 &&
              peer_pad_fp4_rows(65) == 128,
          "peer_pad_fp4_rows must round up to 64-row tiles");

    std::vector<PeerCand> empty;
    const PeerDecision d0 = balance_peer_layer(r, true, false, 1000, 10, 640, 0, 8192, 0, empty);
    check(d0.take == 0, "empty candidates must take 0");

    PeerRates bad;
    std::vector<PeerCand> one{{3, 8, 1'800'000}};
    const PeerDecision d1 = balance_peer_layer(bad, true, false, 1000, 10, 640, 0, 8192, 0, one);
    check(d1.take == 0, "invalid rates must take 0");

    PeerRates nan_r = r;
    nan_r.peer_mmq_b = std::numeric_limits<double>::quiet_NaN();
    check(!nan_r.valid(), "NaN rate must be rejected");
    PeerRates neg_r = r;
    neg_r.main_fp4_a = -1e-6;
    check(!neg_r.valid(), "negative rate must be rejected");
    PeerRates inf_r = r;
    inf_r.link0 = std::numeric_limits<double>::infinity();
    check(!inf_r.valid(), "Inf rate must be rejected");
}

void test_analytical_hardware_scaling() {
    const PeerRates no_fp4 = analytical_peer_rates(28e9, 4e11, 1.8e12, 26e9, 3.2e11, 1.0e12, true, true, 2048, 512, 1'800'000);
    const PeerRates with_fp4 = analytical_peer_rates(28e9, 4e11, 1.8e12, 26e9, 3.2e11, 1.0e12, true, false, 2048, 512, 1'800'000);
    const PeerRates slow_bw = analytical_peer_rates(28e9, 4e11, 4.5e11, 26e9, 3.2e11, 4.5e11, true, false, 2048, 512, 1'800'000);
    check(no_fp4.peer_mmq_b > with_fp4.peer_mmq_b * 2.5,
          "peer without FP4 instructions must pay higher NVFP4 MMQ per-row cost");
    check(slow_bw.main_fp4_a > with_fp4.main_fp4_a && slow_bw.peer_mmq_a > with_fp4.peer_mmq_a,
          "lower device VRAM bandwidth must increase fixed per-expert read cost");
    const PeerRates equal = analytical_peer_rates(28e9, 2e11, 8.96e11, 28e9, 2e11, 8.96e11, true, false, 2048, 512, 1'769'488);
    check(std::fabs(equal.main_mmq_a - equal.peer_mmq_a) < 1e-12,
          "equal cards must price main and peer MMQ per-expert fixed cost identically");
    check(equal.main_fp4_a < equal.peer_mmq_a,
          "main NVFP4 fused path must keep lower fixed per-expert cost than peer MMQ");
    // Short MMQ read (T=128, fp4=false) on equal cards: peer keeps all resident experts instead of spilling to main.
    std::vector<PeerCand> short_cands;
    for (int i = 0; i < 64; ++i) short_cands.push_back({i, 2 + (i % 5), 1'769'488});
    std::vector<PeerCand> short_cands_100 = short_cands;
    const PeerDecision d_short =
        balance_peer_layer(equal, false, false, 1024, 150, 700, 0, 8192, 128ull * 2304ull, short_cands);
    check(d_short.take == 64, "short MMQ read on equal cards must keep all 64 peer experts on peer");
    const PeerDecision d_short_100 =
        balance_peer_layer(equal, false, false, 1024, 100, 700, 0, 8192, 128ull * 2304ull, short_cands_100);
    check(d_short_100.take == 64,
          "short MMQ read with 100 main experts on equal cards must keep all 64 peer experts on peer");
}

void test_high_ram_spill_takes_all_peer() {
    const PeerRates r = analytical_peer_rates(28e9, 4e11, 1.8e12, 26e9, 3.2e11, 1.0e12, true, true, 2560, 512, 2'500'000);
    std::vector<PeerCand> cands;
    for (int i = 0; i < 60; ++i) cands.push_back({i, 12 + (i % 10), 2'500'000});
    const PeerDecision d = balance_peer_layer(r, true, false, 32768, 120, 120 * 64, 200'000'000,
                                              2560 * 4, 2048ull * 2880ull, cands);
    check(d.take == 60, "when main is heavily PCIe-bound on RAM misses, peer should take all 60 experts");
    check(d.best_s < d.none_s, "taking all peer experts must beat k=0");
}

void test_slow_peer_partial_split_beats_both_extremes() {
    PeerRates r;
    r.link0 = 28e9;
    r.link1 = 26e9;
    r.main_fp4_a = 10e-6;
    r.main_fp4_b = 0.2e-6;
    r.peer_mmq_a = 15e-6;
    r.peer_mmq_b = 1.5e-6;
    r.peer_fixed = 100e-6;

    std::vector<PeerCand> cands;
    for (int i = 0; i < 120; ++i) {
        const int rows = (i < 80) ? (4 + (i % 17)) : (80 + (i - 80) * 3);
        cands.push_back({1000 - i, rows, 1'800'000});
    }
    const PeerDecision d = balance_peer_layer(r, true, false, 32768, 128, 128 * 64, 0,
                                              2048 * 4, 2048ull * 2304ull, cands);
    check(d.take > 0 && d.take < 120, "slow peer with skewed routing must pick a partial split (0 < take < P)");
    check(d.best_s < d.none_s, "partial split must beat 0% peer");
    check(d.best_s < d.all_s, "partial split must beat 100% peer");
    for (int i = 0; i < d.take; ++i)
        for (int j = d.take; j < (int) cands.size(); ++j)
            check(cands[(size_t) i].rows <= cands[(size_t) j].rows,
                  "taken peer experts must have <= rows of spilled experts");
}

void test_fp4_tile_padding_prices_light_experts() {
    PeerRates r;
    r.link0 = 100e9;
    r.link1 = 100e9;
    r.main_fp4_a = 0.0;
    r.main_fp4_b = 1.0e-6;
    r.peer_mmq_a = 0.0;
    r.peer_mmq_b = 4.0e-6;
    r.peer_fixed = 0.0;

    std::vector<PeerCand> cands;
    for (int i = 0; i < 100; ++i) cands.push_back({i, 4, 1'000'000});
    const PeerDecision d = balance_peer_layer(r, true, false, 32768, 0, 0, 0, 8192, 0, cands);
    check(d.take > 50, "64-row FP4 tile padding should make offloading light experts to peer strongly preferred");
    check(d.none_s > 6.0e-3, "k=0 main FP4 cost must reflect 100 * 64 padded rows (~6.4 ms)");
}

void test_heavy_rows_exceed_blob_return_bandwidth() {
    PeerRates r;
    r.link0 = 28e9;
    r.link1 = 26e9;
    r.main_fp4_a = 5e-6;
    r.main_fp4_b = 0.1e-6;
    r.peer_mmq_a = 15e-6;
    r.peer_mmq_b = 1.0e-6;
    r.peer_fixed = 100e-6;

    std::vector<PeerCand> c_pcie{{7, 300, 2'000'000}};
    const PeerDecision dp = balance_peer_layer(r, true, false, 32768, 200, 10000, 80'000'000,
                                               2560 * 4, 4096ull * 2880ull, c_pcie);
    check(dp.take == 0, "PCIe-bound main must reject expert whose return rows exceed blob bytes");

    std::vector<PeerCand> c_comp{{7, 300, 2'000'000}};
    const PeerDecision dc = balance_peer_layer(r, true, false, 32768, 200, 10000, 50'000'000,
                                               2560 * 4, 4096ull * 2880ull, c_comp);
    check(dc.take == 1 && dc.best_s < dc.none_s,
          "compute-bound main with spare PCIe headroom should still offload to idle peer");
}

void test_cap_rows_and_determinism() {
    const PeerRates r = analytical_peer_rates(28e9, 4e11, 1.8e12, 26e9, 3.2e11, 1.0e12, true, true, 2048, 512, 1'800'000);
    std::vector<PeerCand> c1{{5, 10, 1'800'000}, {2, 10, 1'800'000}, {9, 10, 1'800'000}, {1, 20, 1'800'000}};
    std::vector<PeerCand> c2{{1, 20, 1'800'000}, {9, 10, 1'800'000}, {5, 10, 1'800'000}, {2, 10, 1'800'000}};
    const PeerDecision d1 = balance_peer_layer(r, true, false, 25, 100, 100 * 64, 100'000'000, 8192, 0, c1);
    const PeerDecision d2 = balance_peer_layer(r, true, false, 25, 100, 100 * 64, 100'000'000, 8192, 0, c2);
    check(d1.take == 2 && d2.take == 2, "cap_rows=25 must cap take to 2 experts (20 rows <= 25)");
    check(d1.all_s == 0.0, "all_s must remain 0 when cap_rows stops before k == P");
    check(c1[0].expert == 2 && c1[1].expert == 5, "tie-breaking must sort ascending by expert ID");
    check(c2[0].expert == 2 && c2[1].expert == 5, "input permutation must produce identical sorted prefix");
}

void test_non_fp4_main_mmq_path() {
    PeerRates r;
    r.link0 = 100e9;
    r.link1 = 100e9;
    r.main_mmq_a = 0.0;
    r.main_mmq_b = 1.0e-6;
    r.main_fp4_a = 100.0e-6;
    r.main_fp4_b = 50.0e-6;
    r.peer_mmq_a = 5.0e-6;
    r.peer_mmq_b = 2.0e-6;
    r.peer_fixed = 0.0;

    std::vector<PeerCand> light;
    for (int i = 0; i < 100; ++i) light.push_back({i, 4, 100'000});
    const PeerDecision d = balance_peer_layer(r, false, false, 32768, 0, 0, 0, 8192, 0, light);
    check(std::fabs(d.none_s - 0.4e-3) < 1e-9,
          "main_is_fp4=false must price 100 * 4 unpadded rows (0.4 ms) via main_mmq_b");
    check(d.take == 23, "main_is_fp4=false compute-bound split must balance at exact take == 23");
}

void test_peer_exclusive_and_cpu_share() {
    PeerRates r;
    r.link0 = 50e9;
    r.link1 = 12e9;
    r.main_fp4_a = 10e-6;
    r.main_fp4_b = 0.2e-6;
    r.peer_mmq_a = 15e-6;
    r.peer_mmq_b = 1.2e-6;
    r.peer_fixed = 50e-6;

    std::vector<PeerCand> c_norm, c_excl;
    for (int i = 0; i < 60; ++i) {
        c_norm.push_back({i, 32, 2'500'000});
        c_excl.push_back({i, 32, 2'500'000});
    }
    const uint64_t act_bytes = 4096ull * 2304ull;
    const PeerDecision dn = balance_peer_layer(r, true, false, 32768, 128, 128 * 64, 0, 8192, act_bytes, c_norm);
    const PeerDecision de = balance_peer_layer(r, true, true, 32768, 128, 128 * 64, 0, 8192, act_bytes, c_excl);
    const double t_peer_act = (double) act_bytes * (1.0 / r.link0 + 1.0 / r.link1);
    const double expected_excl_48 = t_peer_act + r.peer_fixed + 48.0 * (r.peer_mmq_a + 32.0 * r.peer_mmq_b);
    check(dn.take == 43, "non-exclusive baseline should balance at take == 43");
    check(de.take == 48, "peer-exclusive concurrent D2H spill must balance at exact take == 48");
    check(de.none_s > dn.none_s, "peer-exclusive k=0 must price peer D2H transfer of spilled blobs");
    check(std::fabs(de.best_s - expected_excl_48) < 1e-6,
          "peer-exclusive best_s must match concurrent D2H timing (~3.59 ms)");

    // CPU share reduces effective RAM streaming pressure on link0.
    std::vector<PeerCand> c_no_cpu, c_cpu;
    for (int i = 0; i < 40; ++i) {
        c_no_cpu.push_back({i, 48, 2'000'000});
        c_cpu.push_back({i, 48, 2'000'000});
    }
    const PeerDecision d_nc = balance_peer_layer(r, true, false, 32768, 128, 128 * 64, 200'000'000, 8192, act_bytes, c_no_cpu, 0.0);
    const PeerDecision d_wc = balance_peer_layer(r, true, false, 32768, 128, 128 * 64, 200'000'000, 8192, act_bytes, c_cpu, 0.6);
    check(d_wc.best_s < d_nc.best_s && d_wc.take <= d_nc.take,
          "positive cpu_share must lower main RAM streaming cost and take no more peer experts");
}

void test_peer_reduce_fixed_assignment() {
    // 1) Fixed-assignment invariant across all chunk sizes: take, none_s, and all_s always match raw, and best_s <= raw.
    const PeerRates r35 = analytical_peer_rates(27.9e9, 4.0e11, 1.8e12, 26.3e9, 3.2e11, 1.0e12, true, true, 2048, 512, 1'769'488);
    for (int64_t T : {512, 1024, 2048, 4096, 6118}) {
        std::vector<PeerCand> c_raw, c_opt;
        for (int i = 0; i < 100; ++i) {
            c_raw.push_back({i, 32, 1'769'488});
            c_opt.push_back({i, 32, 1'769'488});
        }
        const uint64_t act = (uint64_t) T * 2304ull;
        const PeerDecision dr = balance_peer_layer(r35, T >= 1024, false, T * 8, 128, 128 * 64, 0, 8192, act, c_raw, 0.0, 0);
        const PeerDecision do_ = balance_peer_layer(r35, T >= 1024, false, T * 8, 128, 128 * 64, 0, 8192, act, c_opt, 0.0, T);
        check(do_.take == dr.take, "fixed-assignment reduction must keep raw take across chunk sizes");
        check(do_.none_s == dr.none_s && do_.all_s == dr.all_s, "none_s and all_s must match raw");
        check(do_.best_s <= dr.best_s, "fixed-assignment reduction must never exceed raw best_s");
        check(do_.reduce == (do_.best_s < dr.best_s), "reduce must be true iff best_s strictly beats raw");
    }

    // 2) No-RAM 20/80 layer where unconstrained joint optimization would drop take (spilling peer experts onto main)
    //    to lower cost: fixed-assignment must preserve raw take and stay raw because reduction at raw_take is slower.
    {
        std::vector<PeerCand> c_raw, c_opt;
        for (int i = 0; i < 213; ++i) {
            const int rows = (i < 160) ? (20 + (i % 55)) : (90 + (i - 160) * 4);
            c_raw.push_back({i, rows, 1'769'488});
            c_opt.push_back({i, rows, 1'769'488});
        }
        const uint64_t act = 2048ull * 2304ull;
        const PeerDecision dr = balance_peer_layer(r35, true, false, 16384, 43, 43 * 128, 0, 8192, act, c_raw, 0.0, 0);
        const PeerDecision do_ = balance_peer_layer(r35, true, false, 16384, 43, 43 * 128, 0, 8192, act, c_opt, 0.0, 2048);
        check(dr.take > 150 && dr.take < 213, "no-RAM 20/80 scenario must pick a partial raw prefix");
        check(do_.take == dr.take && !do_.reduce && do_.best_s == dr.best_s,
              "no-RAM 20/80 peer-compute-bound optimum must stay raw at raw_take");
    }

    // 3) Unconstrained reduction would pick a smaller k < raw_take, yet reduction at fixed raw_take STILL beats raw
    //    (guards against a broken post-hoc `red_take == raw_take` check).
    const PeerRates rfn = analytical_peer_rates(27.9e9, 4.0e11, 1.8e12, 26.3e9, 3.2e11, 1.0e12, true, true, 2560, 640, 2'764'816);
    {
        std::vector<PeerCand> c_raw, c_opt;
        for (int i = 0; i < 160; ++i) {
            const int rows = 50 + (i / 4) * 3;
            c_raw.push_back({i, rows, 2'764'816});
            c_opt.push_back({i, rows, 2'764'816});
        }
        const uint64_t act = 4096ull * 2880ull;
        const uint64_t ram_b = 180'000'000;
        const PeerDecision dr = balance_peer_layer(rfn, true, false, 40960, 120, 120 * 128, ram_b, 10240, act, c_raw, 0.0, 0);
        const PeerDecision do_ = balance_peer_layer(rfn, true, false, 40960, 120, 120 * 128, ram_b, 10240, act, c_opt, 0.0, 4096);
        check(dr.take > 0 && do_.take == dr.take && do_.reduce && do_.best_s < dr.best_s,
              "fixed-assignment reduction must win at raw_take even when an unconstrained sweep would shift k");
    }

    // 4) Heavy-peer RAM-spill case (`41 -> 60` regime): raw stops at 41 because the remaining 19 experts exceed the
    //    blob/return break-even; fixed-assignment stays at 41 and reduces iff reduction beats raw at 41.
    {
        const PeerRates r5060 = analytical_peer_rates(27.9e9, 4.0e11, 1.8e12, 26.3e9, 9.0e10, 4.48e11, true, false, 2048, 512, 1'769'488);
        std::vector<PeerCand> c_raw, c_opt;
        for (int i = 0; i < 60; ++i) {
            const int rows = i < 41 ? 160 : 240;
            c_raw.push_back({i, rows, 1'769'488});
            c_opt.push_back({i, rows, 1'769'488});
        }
        const uint64_t act = 6000ull * 2304ull;
        const uint64_t ram_b = 145ull * 1'769'488ull;
        const PeerDecision dr = balance_peer_layer(r5060, true, false, 48000, 51, 51 * 256, ram_b, 8192, act, c_raw, 0.0, 0);
        const PeerDecision do_ = balance_peer_layer(r5060, true, false, 48000, 51, 51 * 256, ram_b, 8192, act, c_opt, 0.0, 6000);
        check(dr.take == 41, "raw optimum in 41/19 break-even scenario must stop at take == 41");
        check(do_.take == 41 && do_.reduce && do_.best_s < dr.best_s,
              "fixed-assignment must stay at take == 41 and enable reduction when profitable there");

        // Same experts with smaller T=2048 vs slower peer compute so raw still takes 41, reduction at 41 is slower.
        PeerRates r_slow = r5060;
        r_slow.peer_mmq_b *= 6.0;
        std::vector<PeerCand> c2_raw = c_raw, c2_opt = c_raw;
        const PeerDecision dr2 = balance_peer_layer(r_slow, true, false, 48000, 51, 51 * 256, ram_b, 8192, act, c2_raw, 0.0, 0);
        const PeerDecision do2 = balance_peer_layer(r_slow, true, false, 48000, 51, 51 * 256, ram_b, 8192, act, c2_opt, 0.0, 6000);
        check(do2.take == dr2.take && !do2.reduce && do2.best_s == dr2.best_s,
              "when serialized reduced return is slower at raw_take, fixed-assignment must stay raw");
    }

    // 5) Eligibility boundary (peer_rows == T stays raw; (T, 2*T) can win), strict tie stays raw, MMQ/exclusive/capped.
    {
        std::vector<PeerCand> eq_cands{{0, 256, 2'764'816}, {1, 256, 2'764'816}};
        const PeerDecision d_eq = balance_peer_layer(rfn, false, false, 4096, 100, 1000, 150'000'000, 10240,
                                                     512ull * 2880ull, eq_cands, 0.0, 512);
        check(!d_eq.reduce, "peer_rows == T must never activate reduction");
    }
    {
        std::vector<PeerCand> mid_raw, mid_red;
        for (int i = 0; i < 100; ++i) {
            mid_raw.push_back({i, 70, 2'764'816});
            mid_red.push_back({i, 70, 2'764'816});
        }
        const uint64_t act = 4096ull * 2880ull;
        const PeerDecision d_raw = balance_peer_layer(rfn, true, false, 40960, 180, 180 * 128, 160'000'000, 10240,
                                                      act, mid_raw, 0.0, 0);
        const PeerDecision d_red = balance_peer_layer(rfn, true, false, 40960, 180, 180 * 128, 160'000'000, 10240,
                                                      act, mid_red, 0.0, 4096);
        check(d_red.take == d_raw.take && d_red.reduce && d_red.best_s < d_raw.best_s,
              "reduction at fixed raw_take must win in (T, 2*T) when main PCIe is saturated");
    }
    {
        PeerRates r_tie = rfn;
        r_tie.link0 = 1e12;
        r_tie.link1 = 1e12;
        std::vector<PeerCand> tie_raw, tie_red;
        for (int i = 0; i < 20; ++i) {
            tie_raw.push_back({i, 50, 1'000'000});
            tie_red.push_back({i, 50, 1'000'000});
        }
        const PeerDecision d_tie_raw = balance_peer_layer(r_tie, false, false, 10000, 50, 5050, 0, 10240, 0, tie_raw, 0.0, 0);
        const PeerDecision d_tie_red = balance_peer_layer(r_tie, false, false, 10000, 50, 5050, 0, 10240, 0, tie_red, 0.0, 512);
        check(d_tie_raw.take == 20 && d_tie_red.take == 20 && d_tie_red.best_s == d_tie_raw.best_s && !d_tie_red.reduce,
              "exact equal raw and reduced costs at k=20 must stay raw");
    }

    // 6) Randomized sweep across FP4/MMQ, normal/exclusive, cpu_share, cap_rows, and skew: verify strict invariants.
    std::mt19937 rng(4790u);
    int rand_reduced = 0, rand_raw = 0;
    for (int iter = 0; iter < 200; ++iter) {
        const bool fp4 = (iter & 1) != 0;
        const bool excl = (iter & 2) != 0;
        const double cpu_sh = (iter & 4) != 0 ? 0.6 : 0.0;
        const int64_t T = (iter % 4 == 0) ? 512 : ((iter % 4 == 1) ? 1024 : ((iter % 4 == 2) ? 2048 : 4096));
        const int n_cands = 10 + (int) (rng() % 180u);
        const uint64_t blob = fp4 ? 1'769'488ull : 3'342'336ull;
        const PeerRates r = (iter % 3 == 0) ? r35 : rfn;
        std::vector<PeerCand> c_raw, c_opt;
        c_raw.reserve((size_t) n_cands);
        int64_t sum_rows = 0;
        for (int i = 0; i < n_cands; ++i) {
            const int rows = 1 + (int) (rng() % (uint32_t) std::max<int64_t>(4, T / 16));
            c_raw.push_back({(int32_t) (n_cands - i), rows, blob});
            sum_rows += rows;
        }
        c_opt = c_raw;
        const int64_t cap = (iter % 7 == 0) ? std::max<int64_t>(1, sum_rows / 2) : (T * 10);
        const int64_t n_main = 20 + (int64_t) (rng() % 140u);
        const int64_t main_r = n_main * (fp4 ? 64 : 24);
        const uint64_t ram_b = (uint64_t) (rng() % 160u) * blob;
        const uint64_t act = (uint64_t) T * 2304ull;
        const PeerDecision dr = balance_peer_layer(r, fp4, excl, cap, n_main, main_r, ram_b, 8192, act, c_raw, cpu_sh, 0);
        const PeerDecision do_ = balance_peer_layer(r, fp4, excl, cap, n_main, main_r, ram_b, 8192, act, c_opt, cpu_sh, T);
        check(do_.take == dr.take, "random: fixed-assignment must match raw take");
        check(do_.none_s == dr.none_s && do_.all_s == dr.all_s, "random: none_s and all_s must match raw");
        check(do_.best_s <= dr.best_s, "random: best_s must not exceed raw best_s");
        check(do_.reduce == (do_.best_s < dr.best_s), "random: reduce flag must match strict cost improvement");
        if (do_.reduce) {
            int64_t taken_rows = 0;
            for (int i = 0; i < do_.take; ++i) taken_rows += c_opt[(size_t) i].rows;
            check(taken_rows > T, "random: reduced prefix must have peer_rows > T");
            ++rand_reduced;
        } else {
            check(do_.best_s == dr.best_s, "random: non-reduced best_s must equal raw best_s");
            ++rand_raw;
        }
    }
    check(rand_reduced > 10 && rand_raw > 10, "random sweep must exercise both reduced and raw decisions");
}

void test_mx8_peer_and_p2p_1hop() {
    const PeerRates mx8 = analytical_peer_rates(
        28e9, 4e11, 1.8e12, 26e9, 3.2e11, 1.0e12, false, true, 2048, 512, 3'522'560, /*mx8_peer=*/true);
    const PeerRates mmq = analytical_peer_rates(
        28e9, 4e11, 1.8e12, 26e9, 3.2e11, 1.0e12, false, true, 2048, 512, 3'522'560, /*mx8_peer=*/false);
    check(mx8.valid(), "mx8_peer analytical rates must be valid");
    check(mx8.main_mmq_b < mmq.main_mmq_b, "mx8_peer main FP8 tensor-core per-row cost must be below MMQ");
    check(std::fabs(mx8.peer_mmq_b - mmq.peer_mmq_b) < 1e-12,
          "mx8_peer BF16 tile per-row cost must match the 128/128 MACs/SM-cycle ratio against MMQ");
    check(mx8.peer_mmq_a < mmq.peer_mmq_a, "mx8_peer zero-copy per-expert read cost must be below staged MMQ");
    check(std::fabs(mx8.peer_fixed - mmq.peer_fixed) < 1e-12, "mx8_peer must keep the shared peer_fixed overhead");

    std::vector<PeerCand> c_no_p2p, c_p2p;
    for (int i = 0; i < 48; ++i) c_no_p2p.push_back({i, 8 + (i % 12), 3'522'560});
    c_p2p = c_no_p2p;
    const PeerDecision d_2hop =
        balance_peer_layer(mx8, false, false, 32768, 120, 120 * 16, 0, 2048 * 4, 2048ull * 4096ull, c_no_p2p, 0.0, 2048,
                           /*p2p_1hop=*/false);
    const PeerDecision d_1hop =
        balance_peer_layer(mx8, false, false, 32768, 120, 120 * 16, 0, 2048 * 4, 2048ull * 4096ull, c_p2p, 0.0, 2048,
                           /*p2p_1hop=*/true);
    check(d_1hop.take > 0 && d_1hop.best_s < d_1hop.none_s, "mx8_peer must offload experts to the peer and beat k=0");
    check(d_1hop.best_s < d_2hop.best_s, "1-hop P2P return/activation pricing must strictly lower modeled peer time");
}

}  // namespace

int main() {
    test_empty_and_invalid();
    test_analytical_hardware_scaling();
    test_high_ram_spill_takes_all_peer();
    test_slow_peer_partial_split_beats_both_extremes();
    test_fp4_tile_padding_prices_light_experts();
    test_heavy_rows_exceed_blob_return_bandwidth();
    test_cap_rows_and_determinism();
    test_non_fp4_main_mmq_path();
    test_peer_exclusive_and_cpu_share();
    test_peer_reduce_fixed_assignment();
    test_mx8_peer_and_p2p_1hop();
    if (g_fail > 0) {
        std::fprintf(stderr, "prefill_peer_balance_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("prefill_peer_balance_test: PASS\n");
    return 0;
}
