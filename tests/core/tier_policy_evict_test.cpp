// tests/core/tier_policy_evict_test.cpp - the main card's victim policy and the data-driven choice between freq and lru
// on synthetic streams: the 48 GiB cold start, the window scores, the hysteresis and the probe across phases.
#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::core::policy;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

int main() {
    // the main card's victim policy: auto splits at 48 GiB (6000 freq, 4000/Ada lru) as the COLD START; explicit values stay
    constexpr uint64_t GiB = 1ull << 30;
    CHECK(resolve_evict_policy(EvictPolicy::Auto, 96 * GiB) == EvictPolicy::Freq);
    CHECK(resolve_evict_policy(EvictPolicy::Auto, kFreqVramThreshold) == EvictPolicy::Freq);
    CHECK(resolve_evict_policy(EvictPolicy::Auto, kFreqVramThreshold - 1) == EvictPolicy::Lru);
    CHECK(resolve_evict_policy(EvictPolicy::Auto, 24 * GiB) == EvictPolicy::Lru);
    CHECK(resolve_evict_policy(EvictPolicy::Lru, 96 * GiB) == EvictPolicy::Lru);
    CHECK(resolve_evict_policy(EvictPolicy::Freq, 24 * GiB) == EvictPolicy::Freq);
    {
        EvictPolicy p = EvictPolicy::Auto;
        CHECK(evict_policy_from_name("freq", p) && p == EvictPolicy::Freq);
        CHECK(evict_policy_from_name("lru", p) && p == EvictPolicy::Lru);
        CHECK(evict_policy_from_name("auto", p) && p == EvictPolicy::Auto);
        CHECK(!evict_policy_from_name("random", p));
        CHECK(!evict_policy_from_name(nullptr, p));
        CHECK(std::string(evict_policy_name(EvictPolicy::Freq)) == "freq");
    }

    // the data choice: a window's cost, the sliding stats, the hysteresis, the cold start and probing across phases
    {
        // a window of 100 routed lookups whose cost per lookup is `cost`: PCIe fetches up to 1, SSD reads above
        const auto window_of = [](double cost) {
            if (cost <= 1.0) {
                const uint64_t peer = (uint64_t) std::llround(cost * 100.0);
                return EvictWindow{100 - peer, peer, 0, 0};
            }
            const uint64_t file = (uint64_t) std::llround(cost * 100.0 / kEvictCostFile);
            return EvictWindow{100 - file, 0, 0, file};
        };
        CHECK(evict_cost(EvictWindow{10, 0, 0, 0}) == 0.0);   // a main card hit is free
        CHECK(evict_cost(EvictWindow{0, 1, 0, 0}) == kEvictCostPeer);
        CHECK(evict_cost(EvictWindow{0, 0, 1, 0}) == kEvictCostRam);
        CHECK(evict_cost(EvictWindow{0, 0, 0, 1}) == kEvictCostFile);
        CHECK(kEvictCostPeer < kEvictCostRam && kEvictCostRam < kEvictCostFile);
        CHECK(evict_cost_per_lookup(EvictWindow{}) == 0.0);
        CHECK(std::abs(evict_cost_per_lookup(window_of(1.5)) - 1.5) < 1e-9);

        // the sliding ring keeps the last kEvictSamples windows; samples older than the horizon are not compared
        EvictStats st;
        CHECK(st.fresh(0) == 0 && st.mean(0) < 0);
        st.add(1, 1.0);
        st.add(2, 3.0);
        CHECK(st.fresh(2) == 2 && st.mean(2) == 2.0);
        for (uint64_t i = 3; i < 3 + kEvictSamples; ++i) st.add(i, 5.0);
        CHECK(st.n == kEvictSamples && st.fresh(10) == kEvictSamples && st.mean(10) == 5.0);
        CHECK(st.fresh(100) == 0 && st.mean(100) < 0);

        // the lead and its hysteresis: both need kEvictMinSamples fresh windows, and only a kEvictLead lower mean wins
        EvictStats good, bad;
        CHECK(!evict_clearly_better(bad, good, 0));   // no data
        for (uint64_t i = 0; i < kEvictMinSamples; ++i) {
            good.add(i, 10.0);
            bad.add(i, 8.0);
        }
        CHECK(evict_clearly_better(bad, good, kEvictMinSamples));
        CHECK(!evict_clearly_better(good, bad, kEvictMinSamples));
        good.add(10, 10.0);
        good.add(11, 10.0);
        bad.add(10, 9.0);
        bad.add(11, 9.0);   // mean 8.5: exactly the lead, not below it
        CHECK(!evict_clearly_better(bad, good, 12));

        // cold start: with no measured window the cold-start policy stands, whatever it is (the 48 GiB split)
        for (EvictPolicy cold : {EvictPolicy::Freq, EvictPolicy::Lru}) {
            EvictChooser ch(cold);
            CHECK(ch.current() == cold && ch.incumbent() == cold && ch.cold_start() == cold);
            CHECK(ch.observe(window_of(1.0)) == cold);   // one window is not enough to compare
        }

        // phases: the chooser follows a regime change but not noise. Each window costs what the running policy
        // really costs in the phase; phase 1 favors freq (skew), phase 2 favors lru (a moving working set).
        EvictChooser ch(EvictPolicy::Lru);   // a 4000-class card starts on lru
        int flips = 0;
        EvictPolicy prev = ch.incumbent();
        const auto run_phase = [&](int windows, double freq_cost, double lru_cost) {
            for (int i = 0; i < windows; ++i) {
                const EvictPolicy run = ch.current();
                (void) ch.observe(window_of(run == EvictPolicy::Freq ? freq_cost : lru_cost));
                if (ch.incumbent() != prev) {
                    ++flips;
                    prev = ch.incumbent();
                }
            }
        };
        run_phase(120, 0.5, 3.0);
        CHECK(ch.incumbent() == EvictPolicy::Freq);
        const int settled = flips;
        run_phase(160, 2.0, 0.5);   // the phase turns: lru must win it back through a probe
        CHECK(ch.incumbent() == EvictPolicy::Lru);
        CHECK(flips == settled + 1);   // one switch, no thrash

        // hysteresis on noise: costs inside the band never switch, from either cold start
        for (EvictPolicy cold : {EvictPolicy::Freq, EvictPolicy::Lru}) {
            EvictChooser h(cold);
            for (int i = 0; i < 200; ++i) {
                const EvictPolicy run = h.current();
                (void) h.observe(window_of(run == EvictPolicy::Freq ? 1.0 : 1.10));   // 10% < kEvictLead
            }
            CHECK(h.incumbent() == cold);
        }

        // a probe runs the other policy for one warmup and one scored window, then returns to the incumbent
        {
            EvictChooser p(EvictPolicy::Freq);
            int lru_windows = 0;
            for (int i = 0; i < 40; ++i) {
                lru_windows += p.current() == EvictPolicy::Lru;
                (void) p.observe(window_of(p.current() == EvictPolicy::Freq ? 1.0 : 1.2));   // lru never leads clearly
            }
            CHECK(p.incumbent() == EvictPolicy::Freq);
            CHECK(lru_windows >= 2 && lru_windows <= 8);   // probed, but not run at length
        }
    }

    // freq vs lru on synthetic streams, with the engine's decay: every half_life tokens the counts halve
    {
        constexpr int n_expert = 16, slots = 4, half_life = 64, win = 100;
        std::vector<uint16_t> looks((size_t) n_expert, 0);
        std::vector<uint64_t> stamp((size_t) n_expert, 0);
        std::vector<int32_t> resident((size_t) slots, -1);
        // one stream, both policies: the state resets per run, hits are counted on the same accesses; `costs` gets
        // the fetch cost per lookup of every window of `win` accesses (a miss is a RAM read)
        const auto run = [&](const std::vector<int>& stream, bool by_freq, std::vector<double>* costs = nullptr) {
            std::fill(looks.begin(), looks.end(), (uint16_t) 0);
            std::fill(stamp.begin(), stamp.end(), (uint64_t) 0);
            std::fill(resident.begin(), resident.end(), -1);
            int hits = 0, misses = 0;
            for (size_t t = 0; t < stream.size(); ++t) {
                if (t > 0 && t % (size_t) half_life == 0)
                    for (uint16_t& v : looks) v >>= 1;
                const int e = stream[t];
                stamp[(size_t) e] = t + 1;
                count_look(looks[(size_t) e]);
                if (std::find(resident.begin(), resident.end(), e) != resident.end()) {
                    ++hits;
                } else {
                    ++misses;
                    int v = -1;
                    for (int s = 0; s < slots; ++s) {
                        if (resident[(size_t) s] < 0) { v = s; break; }
                        if (v < 0) { v = s; continue; }
                        const int o = resident[(size_t) s], b = resident[(size_t) v];
                        const bool better = by_freq ? yields_before(looks[(size_t) o], stamp[(size_t) o],
                                                                   looks[(size_t) b], stamp[(size_t) b])
                                                    : stamp[(size_t) o] < stamp[(size_t) b];
                        if (better) v = s;
                    }
                    resident[(size_t) v] = e;
                }
                if (costs && (t + 1) % (size_t) win == 0) {
                    costs->push_back((double) misses * kEvictCostRam / win);
                    misses = 0;
                }
            }
            return hits;
        };
        std::vector<int> skew, local, uniform;
        for (int rep = 0; rep < 50; ++rep)
            for (int e = 0; e < n_expert; ++e)
                for (int i = 0, n = 16 >> std::min(e, 4); i < n; ++i) skew.push_back(e);
        for (int phase = 0; phase < 8; ++phase)
            for (int i = 0; i < 100; ++i) local.push_back((phase % 4) * 4 + (i % 4));
        {
            uint64_t seed = 12345;   // a uniform routing with repeats: no policy has a hot set to keep
            for (int i = 0; i < 1600; ++i) {
                seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                uniform.push_back((int) ((seed >> 33) % n_expert));
            }
        }
        std::vector<double> skew_freq_c, skew_lru_c, local_freq_c, local_lru_c, uniform_freq_c, uniform_lru_c;
        const int skew_freq = run(skew, true, &skew_freq_c), skew_lru = run(skew, false, &skew_lru_c);
        const int local_freq = run(local, true, &local_freq_c), local_lru = run(local, false, &local_lru_c);
        const int uniform_freq = run(uniform, true, &uniform_freq_c), uniform_lru = run(uniform, false, &uniform_lru_c);
        std::printf("  freq vs lru hits: skew %d/%d, local %d/%d, uniform %d/%d\n", skew_freq, skew_lru, local_freq,
                    local_lru, uniform_freq, uniform_lru);
        CHECK(skew_freq > skew_lru);       // a skewed routing: the use count keeps the hot set
        CHECK(local_lru > local_freq);     // a moving working set: last-used follows it
        // round robin/uniform: neither policy has a hot set, so neither has a real edge (the printed numbers differ
        // by noise) - the chooser below must keep its cold start there.

        // the same patterns decide the chooser: fed only the running policy's simulated window cost, it ends on
        // the policy the simulation measures as better - and keeps the cold start where they tie
        const auto follow = [](EvictPolicy cold, const std::vector<double>& fc, const std::vector<double>& lc, int rounds) {
            EvictChooser ch(cold);
            for (int r = 0; r < rounds; ++r)
                for (size_t i = 0; i < fc.size(); ++i) {
                    const auto& w = [&] {
                        const double cost = ch.current() == EvictPolicy::Freq ? fc[i] : lc[i];
                        const uint64_t peer = (uint64_t) std::llround(cost * 100.0);
                        return EvictWindow{100 - peer, peer, 0, 0};
                    }();
                    (void) ch.observe(w);
                }
            return ch.incumbent();
        };
        CHECK(follow(EvictPolicy::Lru, skew_freq_c, skew_lru_c, 3) == EvictPolicy::Freq);
        CHECK(follow(EvictPolicy::Freq, local_freq_c, local_lru_c, 6) == EvictPolicy::Lru);
        CHECK(follow(EvictPolicy::Lru, uniform_freq_c, uniform_lru_c, 3) == EvictPolicy::Lru);
        CHECK(follow(EvictPolicy::Freq, uniform_freq_c, uniform_lru_c, 3) == EvictPolicy::Freq);
    }

    if (g_fail) return 1;
    std::printf("tier_policy_evict_test: ok\n");
    return 0;
}
