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
    CHECK(evict_half_life(EvictPolicy::Freq, 0) == kFreqHalfLife);
    CHECK(evict_half_life(EvictPolicy::Lru, 0) == 0);
    CHECK(evict_half_life(EvictPolicy::Freq, 64) == 64);
    CHECK(evict_half_life(EvictPolicy::Lru, 64) == 64);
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

        // Expiring just one sample changes both the mean and whether there is enough evidence to switch.
        EvictStats trial, current;
        trial.add(0, 1.0);
        trial.add(1, 3.0);
        current.add(1, 5.0);
        current.add(2, 5.0);
        CHECK(evict_clearly_better(trial, current, kEvictHorizon - 1));
        CHECK(trial.fresh(kEvictHorizon) == 1 && trial.mean(kEvictHorizon) == 3.0);
        CHECK(!evict_clearly_better(trial, current, kEvictHorizon));
        trial.add(kEvictHorizon, 3.0);
        CHECK(evict_clearly_better(trial, current, kEvictHorizon));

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
        CHECK(ch.switches() == (uint64_t) flips);

        // a full reset discards every old cost sample and returns to the cold-start policy
        CHECK(ch.stats(EvictPolicy::Freq).n > 0 && ch.stats(EvictPolicy::Lru).n > 0 && ch.windows() > 0);
        ch.reset();
        CHECK(ch.current() == EvictPolicy::Lru && ch.incumbent() == EvictPolicy::Lru);
        CHECK(ch.windows() == 0 && ch.switches() == 0);
        CHECK(ch.stats(EvictPolicy::Freq).n == 0 && ch.stats(EvictPolicy::Lru).n == 0);
        CHECK(ch.stats(EvictPolicy::Freq).fresh(0) == 0 && ch.stats(EvictPolicy::Lru).fresh(0) == 0);

        // A phase boundary changes only the window accounting. It must not settle a probe or discard its warmup.
        const auto feed = [&](EvictChooser& chooser) {
            const EvictPolicy run = chooser.current();
            (void) chooser.observe(window_of(run == EvictPolicy::Freq ? 3.0 : 0.5));
        };
        EvictChooser probe(EvictPolicy::Freq);
        feed(probe);
        feed(probe);   // the second incumbent window starts the Lru probe warmup
        CHECK(probe.current() == EvictPolicy::Lru && probe.incumbent() == EvictPolicy::Freq);
        CHECK(probe.switches() == 0);
        const uint64_t probe_window_count = probe.windows();
        const int probe_freq_samples = probe.stats(EvictPolicy::Freq).n;
        const int probe_lru_samples = probe.stats(EvictPolicy::Lru).n;
        EvictPhaseWindows phase_windows;
        EvictWindow ended;
        phase_windows.active().main = 1;   // a thin decode window is dropped at the phase boundary
        CHECK(!phase_windows.begin(kEvictPhaseRows + 1, ended) && phase_windows.prompt_phase);
        CHECK(probe.current() == EvictPolicy::Lru && probe.incumbent() == EvictPolicy::Freq);
        CHECK(probe.switches() == 0 && probe.windows() == probe_window_count);
        CHECK(probe.stats(EvictPolicy::Freq).n == probe_freq_samples &&
              probe.stats(EvictPolicy::Lru).n == probe_lru_samples);
        feed(probe);   // the probe warmup is discarded, not restarted by the prompt
        CHECK(probe.current() == EvictPolicy::Lru && probe.incumbent() == EvictPolicy::Freq);
        feed(probe);   // one Lru sample is not a clear lead; the incumbent returns
        CHECK(probe.current() == EvictPolicy::Freq && probe.incumbent() == EvictPolicy::Freq);
        CHECK(probe.switches() == 0);

        // A later probe with two Lru samples and a clear lead still switches exactly once.
        EvictChooser winner(EvictPolicy::Freq);
        for (int i = 0; i < 5; ++i) feed(winner);   // the first probe fails; its warmup then settles
        for (int i = 0; i < 32 && winner.current() == EvictPolicy::Freq; ++i) feed(winner);
        CHECK(winner.current() == EvictPolicy::Lru && winner.incumbent() == EvictPolicy::Freq);
        CHECK(winner.switches() == 0 && winner.stats(EvictPolicy::Lru).n == 1);
        feed(winner);   // the second probe warmup
        feed(winner);   // its second sample is below 85% of the incumbent's cost
        CHECK(winner.current() == EvictPolicy::Lru && winner.incumbent() == EvictPolicy::Lru);
        CHECK(winner.switches() == 1);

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

    // measured transfer costs: the moving averages per source, the fallback until one is measured, and the peer
    // link's floor
    {
        TransferCost c;
        CHECK(!c.measured() && c.samples == 0);
        c.add(1000, 5000);   // 5 ns/byte, 5000 ns per transfer
        CHECK(c.measured() && c.samples == 1 && c.bytes == 1000 && c.ns == 5000);
        CHECK(std::abs(c.ns_per_byte - 5.0) < 1e-12 && std::abs(c.ns_per_transfer - 5000.0) < 1e-12);
        c.add(1000, 1000);   // 1 ns/byte: the newest sample moves the mean by kAlpha only
        CHECK(std::abs(c.ns_per_byte - (5.0 + TransferCost::kAlpha * (1.0 - 5.0))) < 1e-12);
        CHECK(std::abs(c.ns_per_transfer - (5000.0 + TransferCost::kAlpha * (1000.0 - 5000.0))) < 1e-12);
        c.add(0, 100);      // no bytes: not a sample
        c.add(100, 0);      // no time: not a sample
        CHECK(c.samples == 2);

        // the outlier cap: from kMinSamples on, a burst is winsorized at the ring's Tukey fence (a data quantile,
        // not a fixed percentage), and the ring keeps raw samples so the fence follows a lasting rate
        TransferCost w;
        for (uint64_t i = 1; i <= 8; ++i) w.add(1000, 1000 * i);   // 1..8 ns/byte
        const double q1 = 2.75, q3 = 6.25, fence = q3 + TransferCost::kFence * (q3 - q1);
        CHECK(std::abs(w.fence() - fence) < 1e-12);
        const double before = w.ns_per_byte;
        w.add(1000, 20000);   // 20 ns/byte: capped at the fence
        CHECK(std::abs(w.ns_per_byte - (before + TransferCost::kAlpha * (fence - before))) < 1e-12);
        CHECK(w.ns_per_byte < 12.0);   // uncapped it would sit near before + 1.5
        CHECK(w.bytes == 9000 && w.ns == 36000 + 20000);   // the totals stay raw
        TransferCost fresh;
        for (int i = 0; i < TransferCost::kMinSamples - 1; ++i) fresh.add(1000, 1000);
        CHECK(fresh.fence() == HUGE_VAL);   // too few samples: no cap
        fresh.add(1000, 100000);
        CHECK(fresh.ns_per_byte > 1.0);     // the burst moved the average
        fresh.reset();
        CHECK(!fresh.measured() && fresh.samples == 0 && fresh.ns_per_byte == 0.0);

        // a topology change resets the peer price: the other link is a different cost
        EvictCosts topo;
        topo.peer.add(1u << 20, 5u << 20);
        CHECK(topo.peer.measured());
        topo.set_peer_p2p(false);
        CHECK(!topo.peer.measured() && topo.peer.samples == 0 && !topo.peer_p2p);
        topo.set_peer_p2p(false);   // unchanged: no further reset
        CHECK(!topo.peer.measured());
        // an explicit cost reset clears every source but keeps the link's topology
        topo.ram.add(1000, 2000);
        topo.reset();
        CHECK(!topo.peer.measured() && !topo.ram.measured() && !topo.peer_p2p);

        // cold start: nothing measured, the old weights alone in the named placeholder unit
        const EvictCosts cold;
        CHECK(cold.peer_p2p);   // the header's default matches the old weights; the tier sets it from CUDA
        for (const EvictWindow& w : {EvictWindow{10, 0, 0, 0}, EvictWindow{3, 4, 5, 6}, EvictWindow{0, 0, 0, 7}}) {
            CHECK(std::abs(cold.window_cost(w) - kFallbackNsPerWeight * evict_cost(w)) < 1e-9);
            CHECK(std::abs(cold.window_cost_per_lookup(w) - kFallbackNsPerWeight * evict_cost_per_lookup(w)) < 1e-9);
        }

        // a measured source scales fallback terms instead of mixing them with an unscaled placeholder
        EvictCosts mixed;
        mixed.ram.add(1000, 4000);   // 4 ns/byte and 4000 ns/transfer; fallback scale 2000 ns/weight
        EvictWindow mixed_window;
        mixed_window.ram = 1;
        mixed_window.ram_bytes = 1000;
        mixed_window.file = 1;
        const double mixed_scale = 4000.0 / kEvictCostRam;
        CHECK(std::abs(mixed.window_cost(mixed_window) - (4000.0 + kEvictCostFile * mixed_scale)) < 1e-9);
        EvictWindow file_only;
        file_only.file = 1;
        CHECK(std::abs(mixed.window_cost(file_only) - kEvictCostFile * mixed_scale) < 1e-9);

        // measured: a slow peer (TB-like) and a fast RAM tier price the same bytes apart
        EvictCosts m;
        m.peer.add(1u << 20, 10u << 20);   // 10 ns/byte
        m.ram.add(1u << 20, 1u << 20);     // 1 ns/byte
        m.file.add(1u << 20, 20u << 20);   // 20 ns/byte
        EvictWindow pw;
        pw.peer = 100;
        pw.peer_bytes = 1u << 20;
        EvictWindow rw;
        rw.ram = 100;
        rw.ram_bytes = 1u << 20;
        CHECK(std::abs(m.window_cost(pw) - (double) (10u << 20)) < 1e-6);
        CHECK(std::abs(m.window_cost(rw) - (double) (1u << 20)) < 1e-6);
        CHECK(m.window_cost(pw) > m.window_cost(rw));   // the score prefers the RAM-served window
        CHECK(m.window_cost_per_lookup(pw) > m.window_cost_per_lookup(rw));
        EvictChooser mc(EvictPolicy::Freq);
        CHECK(mc.observe(pw, m) == EvictPolicy::Freq);   // one window never flips the choice

        // no P2P: the peer path crosses host memory, so it is never cheaper than the RAM path for its bytes
        EvictCosts np;
        np.peer.add(1u << 20, 1u << 20);   // an optimistically cheap peer measurement
        np.ram.add(1u << 20, 8u << 20);    // 8 ns/byte
        np.peer_p2p = false;
        CHECK(std::abs(np.window_cost(pw) - (double) (8u << 20)) < 1e-6);   // floored at the RAM path
        np.peer_p2p = true;
        CHECK(std::abs(np.window_cost(pw) - (double) (1u << 20)) < 1e-6);  // P2P: its own measurement
    }

    // phase separation and the fixed window cap: only decode-counted lookups enter the scored window, it closes at
    // exactly kEvictWindowLookups of them, and a prompt-heavy phase closes no window from thin decode data
    {
        EvictPhaseWindows w;
        EvictWindow out;
        CHECK(!w.begin(1, out));   // a decode step
        CHECK(!w.prompt_phase);
        w.active().ram += 5;
        CHECK(w.decode.ram == 5 && w.prompt.lookups() == 0);
        // a prompt chunk: counted apart, never in the scored window; the thin decode sample is dropped, not scored
        CHECK(!w.begin(512, out));
        CHECK(w.prompt_phase);
        CHECK(w.decode.lookups() == 0 && w.dropped == 5 && w.decode_seen() == 5);
        w.active().file += 7;
        CHECK(w.prompt.file == 7 && w.decode.file == 0);
        CHECK(w.prompt_seen() == 7);   // the open prompt window counts in the report too
        // a prompt-heavy phase closes no window: the prompt may fill the cap, the decode window stays empty
        w.active().file += kEvictWindowLookups;
        CHECK(!w.take_full(out));
        // decode resumes; the prompt's lookups stay in the report
        CHECK(!w.begin(1, out));
        CHECK(!w.prompt_phase && w.prompt_lookups == 7 + kEvictWindowLookups);

        // a substantial decode sample a prompt interrupts is scored whole; a thin one is dropped
        EvictWindow got;
        for (uint64_t i = 0; i < kEvictMinWindowLookups; ++i) w.active().main += 1;
        CHECK(w.begin(512, got) && got.lookups() == kEvictMinWindowLookups);
        CHECK(w.decode.lookups() == 0 && w.prompt_phase);
        w.active().file += 3;
        CHECK(!w.begin(1, out));   // the prompt window is never scored
        CHECK(!w.prompt_phase);

        // the cap: exactly kEvictWindowLookups scored lookups close the window, a prompt never does
        CHECK(!w.take_full(out));
        w.active().main += kEvictWindowLookups - 1;
        CHECK(!w.take_full(out));
        w.active().main += 1;
        CHECK(w.take_full(out) && out.lookups() == kEvictWindowLookups);
        CHECK(w.decode.lookups() == 0);
        w.begin(1000, out);
        w.active().file += kEvictWindowLookups;
        CHECK(!w.take_full(out));

        // the split is the documented row heuristic: a chunk of at most kEvictPhaseRows rows counts as decode (a
        // chunked prompt that narrow is not detected), one row more as prompt. The counters expose what it did.
        EvictPhaseWindows h;
        CHECK(!h.begin(kEvictPhaseRows, out) && !h.prompt_phase);
        h.active().main += 2;
        CHECK(h.decode.lookups() == 2);
        CHECK(!h.begin(kEvictPhaseRows + 1, out) && h.prompt_phase);
        CHECK(h.decode.lookups() == 0 && h.dropped == 2 && h.decode_seen() == 2);
        CHECK(h.prompt_seen() == 0);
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
