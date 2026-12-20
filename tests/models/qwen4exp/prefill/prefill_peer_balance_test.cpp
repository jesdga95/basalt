// prefill_peer_balance_test - unit tests for deterministic per-layer peer prefill load balancing.
#include "models/qwen4exp/prefill/peer_balance.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using basalt::prefill::detail::CpuRamCand;
using basalt::prefill::detail::PeerCand;
using basalt::prefill::detail::PeerCpuOffload;
using basalt::prefill::detail::PeerDecision;
using basalt::prefill::detail::PeerRates;
using basalt::prefill::detail::analytical_peer_rates;
using basalt::prefill::detail::balance_peer_layer;
using basalt::prefill::detail::peer_pad_fp4_rows;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_empty_and_invalid() {
    PeerRates bad;
    std::vector<PeerCand> cands{{0, 10, 2'000'000}};
    PeerDecision d = balance_peer_layer(bad, true, false, 1000, 10, 640, 0, 8192, 0, cands);
    check(d.take == 0, "default invalid rates take 0");

    PeerRates nan_r = analytical_peer_rates(28e9, 4.5e11, 26e9, 3.2e11, true, 2560, 768, 2'700'000);
    nan_r.peer_mmq_b = std::numeric_limits<double>::quiet_NaN();
    check(!nan_r.valid(), "NaN compute rate must be rejected");
    d = balance_peer_layer(nan_r, true, false, 1000, 10, 640, 0, 8192, 0, cands);
    check(d.take == 0, "NaN rate takes 0");

    PeerRates inf_r = analytical_peer_rates(28e9, 4.5e11, 26e9, 3.2e11, true, 2560, 768, 2'700'000);
    inf_r.link0 = std::numeric_limits<double>::infinity();
    check(!inf_r.valid(), "+Inf link rate must be rejected");

    PeerRates neg_r = analytical_peer_rates(28e9, 4.5e11, 26e9, 3.2e11, true, 2560, 768, 2'700'000);
    neg_r.main_fp4_a = -1e-6;
    check(!neg_r.valid(), "negative compute rate must be rejected");

    PeerRates good = analytical_peer_rates(28e9, 4.5e11, 26e9, 3.2e11, true, 2560, 768, 2'700'000);
    std::vector<PeerCand> empty;
    d = balance_peer_layer(good, true, false, 1000, 10, 640, 0, 10240, 0, empty);
    check(d.take == 0, "empty cands take 0");

    d = balance_peer_layer(good, true, false, 0, 10, 640, 0, 10240, 0, cands);
    check(d.take == 0, "zero cap_rows take 0");
}

void test_high_ram_spill_takes_all_peer() {
    // Fast main card paired with a slower peer under heavy RAM spill: peer hides behind main's host-link traffic.
    const PeerRates r = analytical_peer_rates(27.9e9, 4.1e11, 26.3e9, 3.2e11, true, 2560, 768, 2'700'000);
    std::vector<PeerCand> cands;
    for (int i = 0; i < 160; ++i) cands.push_back({i, 8 + (i % 16), 2'700'000});
    const PeerDecision d = balance_peer_layer(r, true, false, 32768, 300, 300 * 64, 150ull * 2'700'000ull,
                                              2560 * 4, 1024ull * 2880ull, cands);
    check(d.take == 160, "high RAM spill should take all 160 peer experts");
    check(d.all_s > 0.0 && d.best_s <= d.all_s, "all_s populated when k == P is reached");
    check(d.best_s < d.none_s * 0.70, "peer share should cut layer time >30% under high RAM spill");
}

void test_slow_peer_partial_split_beats_both_extremes() {
    // Slower peer with skewed routing: taking 100% stalls on peer, taking 0% stalls on main PCIe; partial split wins.
    PeerRates r;
    r.link0 = 28e9;
    r.link1 = 26e9;
    r.main_fp4_a = 10e-6;
    r.main_fp4_b = 0.25e-6;
    r.peer_mmq_a = 20e-6;
    r.peer_mmq_b = 1.80e-6;
    r.peer_fixed = 100e-6;

    std::vector<PeerCand> cands;
    for (int i = 0; i < 120; ++i) {
        const int rows = (i < 80) ? (4 + (i % 17)) : (60 + (i - 80) * 2);
        cands.push_back({1000 - i, rows, 1'800'000});
    }
    const PeerDecision d = balance_peer_layer(r, true, false, 32768, 128, 128 * 64, 0,
                                              2048 * 4, 2048ull * 2304ull, cands);
    check(d.take > 0 && d.take < 120, "slow peer should pick a partial split (0 < take < P)");
    check(d.best_s < d.none_s, "partial split must beat 0% peer");
    check(d.best_s < d.all_s, "partial split must beat 100% peer");
    for (int i = 0; i < d.take; ++i) {
        for (int j = d.take; j < (int) cands.size(); ++j) {
            check(cands[(size_t) i].rows <= cands[(size_t) j].rows,
                  "taken peer experts must have <= rows of spilled experts");
        }
    }
}

void test_fp4_tile_padding_prices_light_experts() {
    check(peer_pad_fp4_rows(0) == 0, "pad 0 -> 0");
    check(peer_pad_fp4_rows(1) == 64, "pad 1 -> 64");
    check(peer_pad_fp4_rows(64) == 64, "pad 64 -> 64");
    check(peer_pad_fp4_rows(65) == 128, "pad 65 -> 128");

    // 100 light experts (4 rows each) on main FP4 pay 100 * 64 padded rows, not 100 * 4.
    PeerRates r;
    r.link0 = 100e9;   // compute-bound main
    r.link1 = 100e9;
    r.main_fp4_a = 0.0;
    r.main_fp4_b = 1.0e-6;   // 64 us per 64-row tile on main FP4
    r.peer_mmq_a = 5.0e-6;
    r.peer_mmq_b = 2.0e-6;   // 13 us per 4-row expert on peer (< 64 us padded tile on main!)
    r.peer_fixed = 0.0;

    std::vector<PeerCand> cands;
    for (int i = 0; i < 100; ++i) cands.push_back({i, 4, 1'000'000});
    const PeerDecision d = balance_peer_layer(r, true, false, 32768, 0, 0, 0, 8192, 0, cands);
    check(d.take > 50, "64-row FP4 tile padding should make offloading light experts to peer strongly preferred");
    check(d.none_s > 6.0e-3, "k=0 main FP4 cost must reflect 100 * 64 padded rows (~6.4 ms), not 400 unpadded rows");
}

void test_heavy_rows_exceed_blob_return_bandwidth() {
    // Single expert with 300 rows returns 300 * 10240 = 3.07 MB > 2.0 MB weight blob:
    // - when main is PCIe-bound, returning 3.07 MB > 2.0 MB strictly slows main -> take 0.
    // - when main is compute-bound with spare PCIe headroom, offloading compute still wins -> take 1.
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
    const PeerRates r = analytical_peer_rates(28e9, 4e11, 26e9, 3.2e11, true, 2048, 512, 1'800'000);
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
    // Non-FP4 main card path (main_is_fp4 == false, e.g. Q8_0 / Q4_K / IQ3_XXS MMQ) must select main_mmq_a/b, ignore
    // main_fp4_a/b, and price actual unpadded row counts instead of 64-row FP4 tiles.
    PeerRates r;
    r.link0 = 100e9;   // compute-bound main
    r.link1 = 100e9;
    r.main_mmq_a = 0.0;
    r.main_mmq_b = 1.0e-6;     // 4 us per 4-row expert on main MMQ (unpadded)
    r.main_fp4_a = 100.0e-6;   // sentinel values that must be ignored when main_is_fp4 == false
    r.main_fp4_b = 50.0e-6;
    r.peer_mmq_a = 5.0e-6;
    r.peer_mmq_b = 2.0e-6;     // 13 us per 4-row expert on peer MMQ
    r.peer_fixed = 0.0;

    std::vector<PeerCand> light;
    for (int i = 0; i < 100; ++i) light.push_back({i, 4, 100'000});
    const PeerDecision d = balance_peer_layer(r, false, false, 32768, 0, 0, 0, 8192, 0, light);
    check(std::fabs(d.none_s - 0.4e-3) < 1e-9,
          "main_is_fp4=false must price 100 * 4 unpadded rows (0.4 ms) via main_mmq_b, ignoring FP4 padding/rates");
    check(d.take == 23, "main_is_fp4=false compute-bound split must balance at exact take == 23");
    check(std::fabs(d.best_s - 77 * 4.0e-6) < 1e-9, "main_is_fp4=false best_s must match 77 * 4 us == 308 us");

    // Skewed routing with a slower peer and realistic PCIe traffic on a non-FP4 pack: partial split beats both extremes.
    PeerRates r2;
    r2.link0 = 28e9;
    r2.link1 = 26e9;
    r2.main_mmq_a = 12e-6;
    r2.main_mmq_b = 0.45e-6;
    r2.main_fp4_a = 0.0;   // sentinel: must be ignored when main_is_fp4 == false
    r2.main_fp4_b = 0.0;
    r2.peer_mmq_a = 20e-6;
    r2.peer_mmq_b = 1.60e-6;
    r2.peer_fixed = 80e-6;

    std::vector<PeerCand> skewed;
    for (int i = 0; i < 120; ++i) {
        const int rows = (i < 80) ? (4 + (i % 17)) : (60 + (i - 80) * 2);
        skewed.push_back({1000 - i, rows, 1'800'000});
    }
    const PeerDecision d2 = balance_peer_layer(r2, false, false, 32768, 128, 128 * 12, 0,
                                               2048 * 4, 2048ull * 2304ull, skewed);
    check(d2.take > 0 && d2.take < 120, "non-FP4 slow peer must pick a partial split (0 < take < P)");
    check(d2.best_s < d2.none_s, "non-FP4 partial split must beat 0% peer");
    check(d2.best_s < d2.all_s, "non-FP4 partial split must beat 100% peer");
    for (int i = 0; i < d2.take; ++i) {
        for (int j = d2.take; j < (int) skewed.size(); ++j) {
            check(skewed[(size_t) i].rows <= skewed[(size_t) j].rows,
                  "non-FP4 taken peer experts must have <= rows of spilled experts");
        }
    }
}

void test_peer_exclusive_no_discontinuity() {
    // Under --peer-exclusive, spilled peer blobs D2H-stream concurrently with peer activation H2D rather than
    // adding t_peer_act on top of spilled_bytes / link1.
    PeerRates r;
    r.link0 = 50e9;   // faster main host link
    r.link1 = 12e9;   // narrower peer host link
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
    check(de.take == 48,
          "peer-exclusive concurrent D2H spill must win at exact take == 48 (erroneous serialization shifts to 52)");
    check(de.none_s > dn.none_s, "peer-exclusive k=0 must price peer D2H transfer of spilled blobs");
    check(de.best_s < de.none_s, "peer-exclusive k > 0 must beat k = 0");
    check(std::fabs(de.best_s - expected_excl_48) < 1e-6,
          "peer-exclusive best_s must match concurrent D2H timing (~3.59 ms), not serialized timing (~3.80 ms)");
}

void test_cpu_offload_with_peer_spills() {
    // At 60% CPU share, 2 eligible RAM experts + 1 uncached non-exclusive peer spill yield n_stream = 3 ->
    // cpu_take = llround(1.8) = 2 (offloading BOTH RAM experts), whereas taking the peer expert leaves n_stream = 2 ->
    // cpu_take = llround(1.2) = 1.  That quota bump flips the winning split from take=1 to take=0.
    PeerRates r;
    r.link0 = 20e9;
    r.link1 = 20e9;
    r.main_fp4_a = 10e-6;
    r.main_fp4_b = 0.2e-6;
    r.peer_mmq_a = 15e-6;
    r.peer_mmq_b = 1.0e-6;
    r.peer_fixed = 50e-6;

    PeerCpuOffload cpu;
    cpu.share = 0.6;
    cpu.ram_stream_n = 2;
    cpu.ram_cands = {CpuRamCand{10, 4, 2'500'000}, CpuRamCand{11, 6, 2'500'000}};

    std::vector<PeerCand> uncached{{20, 16, 2'500'000, true, false}};
    const PeerDecision d_uncached =
        balance_peer_layer(r, true, false, 32768, 2, 128, 5'000'000, 8192, 0, uncached, &cpu);
    check(d_uncached.take == 0,
          "non-exclusive uncached peer spill bumps cpu_take 1->2 at 60% share, flipping winner to take == 0");
    check(std::fabs(d_uncached.none_s - 2'500'000.0 / r.link0) < 1e-9,
          "at k=0 both RAM experts go to CPU, leaving only the 2.5 MB spilled peer blob on link0");
    check(d_uncached.none_s < d_uncached.all_s, "k=0 must strictly beat k=1 once spill bumps cpu_take to 2");

    // Contrast: a cached peer copy (cpu_stream=false) does NOT enter cpu_select()'s n_stream, so cpu_take stays 1 at
    // k=0 and taking the peer expert wins.
    std::vector<PeerCand> cached{{20, 16, 2'500'000, false, false}};
    const PeerDecision d_cached =
        balance_peer_layer(r, true, false, 32768, 2, 128, 5'000'000, 8192, 0, cached, &cpu);
    check(d_cached.take == 1, "cached peer copy (cpu_stream=false) keeps cpu_take=1 at k=0, so take == 1 wins");
    check(std::fabs(d_cached.none_s - 5'000'000.0 / r.link0) < 1e-9,
          "with cpu_stream=false only 1 RAM expert is offloaded at k=0 (5.0 MB left on link0)");

    // Under --peer-exclusive, spilled peer experts never enter cpu_select()'s n_stream even if flags are set.
    std::vector<PeerCand> excl{{20, 16, 2'500'000, true, false}};
    const PeerDecision d_excl =
        balance_peer_layer(r, true, true, 32768, 2, 128, 5'000'000, 8192, 0, excl, &cpu);
    check(d_excl.take == 1, "peer-exclusive spill must not count toward cpu_select()'s n_stream");
    check(std::fabs(d_excl.none_s - 5'000'000.0 / r.link0) < 1e-9,
          "peer-exclusive k=0 leaves 5.0 MB on link0 (only 1 RAM expert offloaded)");

    // Spilled CPU-eligible peer expert with fewer rows than a RAM candidate is selected ahead of the RAM candidate.
    PeerCpuOffload cpu2;
    cpu2.share = 0.5;
    cpu2.ram_stream_n = 1;
    cpu2.ram_cands = {CpuRamCand{10, 6, 1'000'000}};
    std::vector<PeerCand> light_peer{{20, 2, 4'000'000, true, true}};
    const PeerDecision d_merge =
        balance_peer_layer(r, true, false, 32768, 1, 64, 1'000'000, 8192, 0, light_peer, &cpu2);
    check(std::fabs(d_merge.none_s - 1'000'000.0 / r.link0) < 1e-9,
          "2-row spilled peer expert (4 MB) must be taken by CPU ahead of 6-row RAM expert (1 MB)");
    check(d_merge.take == 0, "offloading the 4 MB spilled peer expert to CPU leaves take == 0 faster than peer");

    // Promoted expert (on_main && !in_cache) exceeding MAXT still increments cpu_select()'s n_stream with 0 stream
    // bytes: at 60% share, 1 promoted (>MAXT) + 1 eligible RAM + 1 eligible peer spill gives n_stream=3 -> cpu_take=2
    // at k=0 (offloading both eligible experts, 0 bytes on link0, flipping winner to take=0).
    PeerCpuOffload cpu_promo;
    cpu_promo.share = 0.6;
    cpu_promo.ram_stream_n = 2;   // 1 promoted (>MAXT, 0 bytes) + 1 eligible RAM
    cpu_promo.ram_cands = {CpuRamCand{10, 4, 2'500'000}};
    std::vector<PeerCand> elig_peer{{20, 6, 2'500'000, true, true}};
    const PeerDecision d_promo =
        balance_peer_layer(r, true, false, 32768, 2, 128, 2'500'000, 8192, 0, elig_peer, &cpu_promo);
    check(d_promo.take == 0, "promoted >MAXT expert bumping n_stream to 3 flips k=0 cpu_take to 2 (take == 0 wins)");
    check(std::fabs(d_promo.none_s - (r.main_fp4_a + 64.0 * r.main_fp4_b)) < 1e-9,
          "at k=0 both eligible experts offload to CPU, leaving only the promoted expert's compute (0 PCIe bytes)");

    PeerCpuOffload cpu_no_promo = cpu_promo;
    cpu_no_promo.ram_stream_n = 1;   // omitting the promoted expert undercounts n_stream as 2 -> cpu_take=1
    std::vector<PeerCand> elig_peer2{{20, 6, 2'500'000, true, true}};
    const PeerDecision d_no_promo =
        balance_peer_layer(r, true, false, 32768, 2, 128, 2'500'000, 8192, 0, elig_peer2, &cpu_no_promo);
    check(d_no_promo.take == 1, "without promoted expert in n_stream, k=0 cpu_take stays 1 and take == 1 wins");
    check(std::fabs(d_no_promo.none_s - 2'500'000.0 / r.link0) < 1e-9,
          "without promoted expert in n_stream, 2.5 MB remains on link0 at k=0");

    // Promoted CPU-eligible expert (stream_bytes == 0) taken by CPU deducts compute only, not RAM streaming bytes.
    PeerCpuOffload cpu_zero_bytes;
    cpu_zero_bytes.share = 0.5;
    cpu_zero_bytes.ram_stream_n = 2;
    cpu_zero_bytes.ram_cands = {CpuRamCand{5, 2, 0}, CpuRamCand{10, 6, 2'500'000}};
    std::vector<PeerCand> cached_peer{{20, 16, 2'500'000, false, false}};
    const PeerDecision d_zero =
        balance_peer_layer(r, true, false, 32768, 2, 128, 2'500'000, 8192, 0, cached_peer, &cpu_zero_bytes);
    check(std::fabs(d_zero.none_s - 5'000'000.0 / r.link0) < 1e-9,
          "zero-stream-byte promoted expert taken by CPU must not deduct the RAM expert's 2.5 MB streaming bytes");
}

}  // namespace

int main() {
    test_empty_and_invalid();
    test_high_ram_spill_takes_all_peer();
    test_slow_peer_partial_split_beats_both_extremes();
    test_fp4_tile_padding_prices_light_experts();
    test_heavy_rows_exceed_blob_return_bandwidth();
    test_cap_rows_and_determinism();
    test_non_fp4_main_mmq_path();
    test_peer_exclusive_no_discontinuity();
    test_cpu_offload_with_peer_spills();
    if (g_fail > 0) {
        std::fprintf(stderr, "prefill_peer_balance_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("prefill_peer_balance_test: PASS\n");
    return 0;
}
