// tests/spec/draft_policy_test.cpp - DraftPolicy: when does a lookup window beat the MTP's? How many of a drafter's
// stated-chance drafts does a window take?
//
// Simulated rounds with measured window costs (about 10 ms more per token) check that
//   1. with no lookup proposal the MTP window is kept;
//   2. lookup drafts that are mostly rejected stop being taken (their bucket's rate falls);
//   3. lookup drafts that are always accepted are taken, and the window grows with them;
//   4. match-length buckets learn separately (short matches failing does not stop long ones);
//   5. the policy never proposes a window beyond its cap;
//   6. a size measured too dear long ago is measured again.
// Drafter windows (stated chances, DeepSeek's measured shape: about 3.6 ms more per row on 13 ms):
//   7. drafts that are always accepted fill the window, which grows past a size measured too dear at the start;
//   8. middling chances stop the window where another row costs more than it returns;
//   9. a head that overstates its chances is calibrated down, and the window shrinks with it;
//  10. rows that cost little take more drafts at the same chances;
//  11. never more rows than the drafts, nor beyond the cap.
// A drafter with stated chances against a lookup proposal (choose_window):
//  12. no proposal keeps the drafter's window; a long, reliable copy takes a wider window than confident drafts would;
//  13. a short copy that keeps failing loses to confident drafts; windows past 8 rows stay within the cap.
// Drafting against plain rounds (draft_next, observe_round):
//  14. drafting that commits more tokens per ms than plain rounds keeps drafting (after a short plain probe);
//  15. drafting that loses pauses for most rounds, measures itself again, and drafts again when its rounds get cheap;
//  16. an untimed policy always drafts.
// A draft tree, which states no chances, against a copy that does not go on as it does (choose's `parts`):
//  17. the tree keeps the window while its last one held to its end; once one broke off, the long match has it again.
// Over a long run:
//  18. uneven round times never carry a cost out of the measured range, nor do rounds without a time after them.
#include "basalt/spec/draft_policy.hpp"
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

using basalt::spec::DraftPolicy;
using basalt::spec::SuffixDrafter;
using basalt::spec::WideCopy;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
double cost(int t) { return 19.0 + 10.5 * (t - 1); }   // ms per round, measured shape
double ds_cost(int t) { return 13.0 + 3.6 * (t - 1); }  // DeepSeek's round: verify + commit + draft
// rounds of a drafter whose drafts are each accepted with chance `q` (a fixed-seed draw), stating `stated`; returns the
// window the policy picks most often over the last half
int run(DraftPolicy& p, float stated, float q, int rounds, double (*c)(int)) {
    const float ch[5] = {stated, stated, stated, stated, stated};
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    int seen[DraftPolicy::kMaxT + 1] = {};
    for (int i = 0; i < rounds; ++i) {
        const int t = p.window(ch, 5);
        int a = 0;
        while (a < t - 1 && u(rng) < q) ++a;
        p.observe_window(ch, t, a, c(t));
        if (2 * i >= rounds) ++seen[t];
    }
    int best = 1;
    for (int t = 1; t <= DraftPolicy::kMaxT; ++t)
        if (seen[t] > seen[best]) best = t;
    return best;
}
}  // namespace

int run_draft_policy_test() {
    std::printf("draft_policy_test\n");
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));   // MTP windows of 4: 3 tokens each
        const DraftPolicy::Pick k = p.choose(4, 0, 0);
        check(!k.lookup && k.t == 4, "no proposal: the MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));
        for (int t = 2; t <= 6; ++t) p.observe(false, t, 0, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 0, 4, cost(6));      // short matches, all rejected
        check(p.lookup_rate(4) < 0.15, "rejected short-match drafts: their rate falls below 0.15");
        check(!p.choose(4, 5, 4).lookup, "rejected short-match drafts: no longer taken");
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 5, 30, cost(6));     // long matches, all accepted
        check(p.lookup_rate(30) > 0.9, "accepted long-match drafts: their rate rises above 0.9");
        const DraftPolicy::Pick k = p.choose(4, 5, 30);
        check(k.lookup && k.t == 6, "accepted long matches: the full lookup window is taken");
        check(!p.choose(4, 5, 4).lookup, "buckets are separate: short matches still not taken");
        check(p.choose(4, 20, 30).t <= 6, "never beyond the window cap");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 50; ++i) p.observe(false, 3, 2, 0, cost(3));      // a very good MTP: 3 of 3 tokens
        for (int t = 2; t <= 8; ++t) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 4, 2, 8, cost(4));       // lookup at q ~ 0.67
        check(!p.choose(3, 7, 8).lookup, "a mediocre lookup does not replace a strong MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a near-perfect MTP, only size 4 seen
        const DraftPolicy::Pick k = p.choose(4, 5, 40);
        check(k.lookup && k.t == 6, "an unmeasured size is probed for a confident lookup");
        for (int i = 0; i < 3; ++i) p.observe(true, 6, 5, 40, 3.0 * cost(6));   // it turns out very expensive
        check(!p.choose(4, 5, 40).lookup, "after the probes, the measured cost decides");
        for (int i = 0; i < 300; ++i) p.observe(false, 4, 3, 0, cost(4));
        check(p.choose(4, 5, 40).lookup, "a size measured long ago is probed again");
    }
    {
        DraftPolicy p(16, 0.03, true, 1.0, true);
        for (int i = 0; i < 8; ++i) p.observe_cost(2, 1.35);
        const float near_tie = 0.34f;
        const double cost_before = p.cost_ms(8), short_before = p.lookup_rate(4), sampled_before = p.lookup_rate(30, true);
        for (int i = 0; i < 40; ++i) {
            p.observe_lookup(8, 7, 30, false);
            p.observe_lookup(8, 0, 0, false);
        }
        const double greedy = p.lookup_rate(30);
        check(greedy > 0.99 && p.lookup_rate(30, true) == sampled_before && p.lookup_rate(4) == short_before,
              "shared suffix successes train only their greedy bucket; series do not train short matches");
        for (int i = 0; i < 40; ++i) p.observe_lookup(8, 0, 30, true);
        check(p.lookup_rate(30, true) < 0.2 && p.lookup_rate(30) == greedy,
              "shared sampled misses do not lower greedy acceptance");
        check(p.cost_ms(8) == cost_before && p.window(&near_tie, 1) == 2 && p.chance_rate(near_tie) == near_tie,
              "shared copies leave costs, last measured width and neural chances intact");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.999f, 0.999f, 0.999f, 0.999f, 0.999f};
        for (int i = 0; i < 20; ++i) {   // a cold start: size 6 measured dear beside size 1
            p.observe_window(nullptr, 1, 0, ds_cost(1));
            p.observe_window(ch, 6, 5, 3.0 * ds_cost(6));
        }
        check(p.window(ch, 5) < 6, "drafter: a size measured dear is not taken at first");
        const int t = run(p, 0.999f, 1.0f, 800, ds_cost);
        check(t == 6, "drafter: accepted drafts fill the window once its cost is known");
        check(p.cost_ms(6) < 1.2 * ds_cost(6), "drafter: the dear size's cost is measured again");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.6f, 0.6f, 0.6f, 0.6f, 0.6f};
        const int t = run(p, 0.6f, 0.6f, 300, ds_cost);
        // E/cost at q 0.6: t1 1/13 = .0769, t2 1.6/16.6 = .0964, t3 1.96/20.2 = .0970, t4 2.18/23.8 = .0914
        check(t == 2 || t == 3, "drafter: middling chances stop at 2 or 3 rows");
        check(p.window(ch, 5) <= 3, "drafter: no deeper than the rows pay");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        const int t0 = run(p, 0.95f, 0.95f, 200, ds_cost);
        DraftPolicy o(6);
        const int t1 = run(o, 0.95f, 0.45f, 300, ds_cost);   // stated 0.95, accepted 0.45
        check(o.chance_rate(0.95f) < 0.7, "drafter: an overstated chance is calibrated down");
        check(t1 < t0, "drafter: the window shrinks with the calibrated chance");
        (void) ch;
    }
    {
        DraftPolicy p(6), q(6);
        const int t_dear = run(p, 0.75f, 0.75f, 300, ds_cost);
        const int t_cheap = run(q, 0.75f, 0.75f, 300, [](int t) { return 13.0 + 0.8 * (t - 1); });
        check(t_cheap > t_dear, "drafter: cheap rows take more drafts at the same chances");
    }
    {
        DraftPolicy p(4);
        const float ch[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        check(p.window(ch, 2) <= 3, "drafter: never more rows than drafts + 1");
        check(p.window(ch, 5) <= 4, "drafter: never beyond the cap");
        check(p.window(ch, 0) == 1, "drafter: no drafts, one row");
    }
    {
        DraftPolicy p(DraftPolicy::kMaxT);
        const float ch[DraftPolicy::kMaxT - 1] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        for (int i = 0; i < 200; ++i) {
            const int t = 1 + i % DraftPolicy::kMaxT;
            p.observe(true, t, t - 1, 40, 20.0 + 1.5 * (t - 1));   // copies behind long matches: all accepted, rows cheap
        }
        const DraftPolicy::Pick none = p.choose_window(ch, 7, 0, 0);
        check(!none.lookup && none.t == p.window(ch, 7), "drafter vs lookup: no proposal, the drafter's window");
        const DraftPolicy::Pick k = p.choose_window(ch, 7, 15, 40);
        check(k.lookup && k.t > 8, "drafter vs lookup: a long reliable copy takes a wide window");
        check(p.choose_window(ch, 7, 40, 40).t <= DraftPolicy::kMaxT, "drafter vs lookup: never beyond the cap");
        for (int i = 0; i < 200; ++i) p.observe(true, 6, 0, 4, 20.0 + 1.5 * 5);   // short matches: the first draft fails
        const float sure[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        check(!p.choose_window(sure, 7, 5, 4).lookup, "drafter vs lookup: a failing short copy loses to sure drafts");
    }
    {   // The cost of a second row is 0.35. Both near ties are inside the 1.5% rate band.
        DraftPolicy p(DraftPolicy::kMaxT, 0.03, true, 1.0, true);
        DraftPolicy ordinary(DraftPolicy::kMaxT), fixed(DraftPolicy::kMaxT, 0.03, false, 1.0, true);
        const float below = 0.34f, above = 0.36f, weak = 0.30f, strong = 0.69f;
        for (int i = 0; i < 7; ++i) p.observe_cost(2, 1.35);
        check(p.window(&below, 1) == 1, "no width preference during warmup");
        p.observe_cost(2, 1.35);
        for (int i = 0; i < 8; ++i) {
            ordinary.observe_cost(2, 1.35);
            fixed.observe_cost(2, 1.35);
        }
        check(ordinary.window(&below, 1) == 1 && fixed.window(&below, 1) == 1, "ordinary and untimed policies keep the best rate");
        check(p.window(&below, 1) == 2 && p.may_verify(&below, 0, 1), "near tie keeps the second row and allows its draft");
        check(p.window(&weak, 1) == 1 && !p.may_verify(&weak, 0, 1), "a clear loss still drops the second row");
        // Lookup expects 1.75 tokens. It beats 1.69 by the 3% margin only at the unadjusted neural rate.
        check(p.choose_window(&strong, 1, 1, 4).lookup, "lookup competes against the unadjusted rate");
        p.observe_cost(1, 1.0);
        check(p.window(&above, 1) == 1 && !p.may_verify(&above, 0, 1), "near tie keeps a single row and stops early");
        p.observe_cost(1, 0.0);
        check(p.window(&above, 1) == 2, "a round without a timing clears the preference");
    }
    {   // may_verify: a draft it rules out is in no window of any later chances, and stopping there keeps the window
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        bool sound = true, same = true;
        int stops = 0, asked = 0;
        for (int pass = 0; pass < 40; ++pass) {
            DraftPolicy p(6);
            const double row = 1.0 + 6.0 * u(rng);   // ms a row on top of a 15 ms round
            for (int i = 0; i < 30 + pass * 7; ++i) {
                float ch[5];
                for (float& c : ch) c = u(rng);
                const int t = p.window(ch, 5);
                int a = 0;
                while (a < t - 1 && u(rng) < ch[a]) ++a;
                p.observe_window(ch, t, a, 15.0 + row * (t - 1));
            }
            for (int k = 0; k < 200; ++k) {
                float ch[5];
                for (float& c : ch) c = u(rng) < 0.3f ? 0.99f + 0.01f * u(rng) : u(rng);
                const int n = 1 + k % 5;
                for (int j = 0; j < n; ++j) {
                    ++asked;
                    if (p.may_verify(ch, j, n)) continue;
                    ++stops;
                    const int cut = p.window(ch, j);   // the drafts made before the stop
                    for (int r = 0; r < 20; ++r) {
                        float full[5];
                        std::copy(ch, ch + 5, full);
                        for (int i = j + 1; i < n; ++i) full[i] = r == 0 ? 1.0f : u(rng);
                        const int t = p.window(full, n);
                        sound = sound && t <= j + 1;
                        same = same && t == cut;
                    }
                    break;
                }
            }
        }
        std::printf("  (may_verify stopped %d of %d asks)\n", stops, asked);
        check(sound, "may_verify: a draft ruled out is in no window of any later chances");
        check(same, "may_verify: the window of the drafts made is the full window");
        check(stops > asked / 10, "may_verify: drafts are ruled out");
        DraftPolicy p(6);
        for (int i = 0; i < 100; ++i) {   // prose-like: a first draft at 0.6, a second at 0.45
            const float ch[5] = {0.6f, 0.45f, 0.45f, 0.45f, 0.45f};
            const int t = p.window(ch, 2);
            p.observe_window(ch, t, i % 5 < 3 ? std::min(1, t - 1) : 0, 16.0 + 4.0 * (t - 1));
        }
        const float lo[2] = {0.6f, 0.2f};
        check(p.window(lo, 2) <= 2 && !p.may_verify(lo, 1, 2), "may_verify: a weak second draft is not made");
        const float none[1] = {0.0f};
        check(!p.may_verify(none, 0, 0) && !p.may_verify(none, 5, 5), "may_verify: no draft past the drafts or the cap");
    }
    {   // an untimed policy ignores round times: the same outcomes give the same picks whatever the clock said
        DraftPolicy fast(8, 0.03, false), slow(8, 0.03, false);
        std::mt19937 rng(7);
        std::uniform_int_distribution<int> acc(0, 5);
        bool same = true;
        for (int i = 0; i < 300; ++i) {
            const int t = 2 + i % 6, a2 = std::min(acc(rng), t - 1), m = 3 + (i * 5) % 40;
            const bool lk = i % 3 == 0;
            fast.observe(lk, t, a2, m, 10.0 + 7.0 * t);
            slow.observe(lk, t, a2, m, 55.0 - 3.0 * t + (i % 11));
            const DraftPolicy::Pick x = fast.choose(t, 5 + i % 9, m), y = slow.choose(t, 5 + i % 9, m);
            same = same && x.lookup == y.lookup && x.t == y.t;
        }
        check(same, "untimed: the picks do not depend on the round times");
    }
    {   // resident vs spilled prior: on-card placement flattens unmeasured row cost; spilled matches the CPU-spilled shape
        DraftPolicy def(DraftPolicy::kMaxT), res(DraftPolicy::kMaxT, 0.03, true, 0.0);
        DraftPolicy spilled(DraftPolicy::kMaxT, 0.03, true, 0.45);
        bool exact = true;
        for (int t = 1; t <= DraftPolicy::kMaxT; ++t) exact = exact && def.cost_ms(t) == spilled.cost_ms(t);
        check(exact, "spill prior: spilled off-card share matches the CPU-spilled shape");
        check(res.cost_ms(1) == def.cost_ms(1) && res.cost_ms(8) < spilled.cost_ms(8),
              "spill prior: on-card placement has a flatter unmeasured row cost than spilled");
        const float block[4] = {0.78f, 0.50f, 0.81f, 0.97f};
        check(res.window(block, 4) > spilled.window(block, 4),
              "spill prior: non-monotonic block drafts take a wider window when resident");
        const int learned = run(res, 0.6f, 0.6f, 300, ds_cost);
        check(learned <= 3, "spill prior: measured round times still govern once observed");
    }
    {
        // observe_cost calibrates window cost ratios without altering drafter confidence bins.
        DraftPolicy p(16, 0.03, true, 0.0), cold(16, 0.03, true, 0.0);
        const double q0 = p.chance_rate(0.05f);
        cold.observe_cost(1, 12.0);
        p.observe_cost(1, 12.0);
        for (int i = 0; i < 24; ++i) {
            p.observe_cost(1, 12.0);
            p.observe_cost(3, 12.4);
            p.observe_cost(8, 13.1);
        }
        check(p.cost_ms(8) / p.cost_ms(1) < cold.cost_ms(8) / cold.cost_ms(1) &&
                  p.cost_ms(8) < p.cost_ms(1) * 1.25,
              "observe_cost: learns flat resident cost curve across early windows");
        check(p.chance_rate(0.05f) == q0, "observe_cost: leaves drafter confidence bins untouched");
    }
    {
        // rounds of a loop: plain 7 ms; drafted rounds commit `tok` tokens in `dms` ms (from round `cheap` on, `dms2`)
        const auto loop = [](DraftPolicy& p, int rounds, double tok, double dms, int cheap, double dms2, int& drafted) {
            bool before = false;
            drafted = 0;
            for (int i = 0; i < rounds; ++i) {
                const bool now = p.draft_next();
                const double ms = (i >= cheap ? dms2 : dms) * (now ? 1.0 : 0.0) + (now ? 0.0 : 7.0);
                p.observe_round(before, now, before ? 3 : 1, before && now ? (int) tok : 1, ms);
                if (now && i >= rounds / 2) ++drafted;
                before = now;
            }
        };
        DraftPolicy good(5);
        int d = 0;
        loop(good, 400, 2.0, 9.0, 1 << 30, 0.0, d);   // 0.22 tokens/ms against 0.14
        check(d > 190, "drafting that pays: drafts nearly every round");
        DraftPolicy bad(5);
        loop(bad, 800, 1.2, 9.5, 1 << 30, 0.0, d);    // 0.126 tokens/ms against 0.143
        check(d < 60, "drafting that loses: paused for most rounds");
        check(bad.plain_rate() > bad.drafting_rate(), "drafting that loses: measured below plain rounds");
        DraftPolicy turn(5);
        loop(turn, 2000, 1.2, 9.5, 400, 5.0, d);      // drafting gets cheap: 0.24 tokens/ms
        check(d > 900, "drafting that turns cheap: drafts again");
        DraftPolicy fixed(5, 0.03, false);
        loop(fixed, 100, 1.0, 50.0, 1 << 30, 0.0, d);
        check(d == 50, "untimed: always drafts");
    }
    {
        DraftPolicy full(DraftPolicy::kMaxT);
        DraftPolicy mixed(DraftPolicy::kMaxT, 0.03, true, 0.2);
        bool mono_full = true, mono_mixed = true;
        for (int t = 1; t <= DraftPolicy::kMaxT; ++t) {
            const double cf = full.cost_ms(t), cm = mixed.cost_ms(t);
            mono_full = mono_full && std::isfinite(cf) && cf > 0.0 && (t == 1 || cf > full.cost_ms(t - 1));
            mono_mixed = mono_mixed && std::isfinite(cm) && cm > 0.0 && (t == 1 || cm > mixed.cost_ms(t - 1));
        }
        check(mono_full && mono_mixed, "kShape covers 1..kMaxT with finite strictly increasing costs");
        const float zero[20] = {};
        check(full.window(zero, 20) == 1, "zero-acceptance drafts do not pick t >= 17");
        const double cost = full.cost_ms(DraftPolicy::kMaxT);
        full.observe(true, 64, 63, 0, 100.0);
        check(full.cost_ms(DraftPolicy::kMaxT) == cost, "a wider series leaves the calibrated costs alone");
        full.observe_cost(17, 40.0);
        bool finite_after = true;
        for (int t = 1; t <= DraftPolicy::kMaxT; ++t)
            finite_after = finite_after && std::isfinite(full.cost_ms(t)) && full.cost_ms(t) > 0.0;
        check(finite_after, "observe_cost(17, 40.0) keeps every cost finite and positive");
    }
    {   // uneven round times move the scale and the bases apart: over a long run no cost may leave the measured range
        DraftPolicy p(6);
        const float sure[5] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        p.observe_cost(1, 10.0);        // goes stale: the drift must not come back through its base
        bool held = true;
        for (int i = 0; i < 1000000; ++i) {
            p.observe_cost(4, i % 2 ? 10.0 : 40.0);
            const double c = p.cost_ms(4);
            held = held && c > 10.0 && c < 40.0;
        }
        check(held, "a million uneven rounds keep a size's cost between its fastest and slowest round");
        const double before = p.cost_ms(4), one = p.cost_ms(1);
        for (int i = 0; i < 100; ++i) p.observe_cost(4, 0.0);
        check(p.cost_ms(4) == before && p.cost_ms(1) == one, "rounds without a time leave every cost as it was");
        p.observe_cost(4, before);
        check(std::fabs(p.cost_ms(4) - before) < 1e-9 * before, "the next timed round goes on from there");
        for (int i = 0; i < 300; ++i) p.observe_cost(1 + i % 6, 25.0);
        bool settled = true;
        for (int t = 1; t <= 6; ++t) settled = settled && std::fabs(p.cost_ms(t) - 25.0) < 1.0;
        check(settled && p.window(sure, 5) == 6, "after them, even rounds settle every cost and sure drafts fill the window");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}

int run_wide_copy_test() {
    g_fail = 0;
    std::printf("wide_copy_test\n");
    constexpr int kNeural = 4, kLookup = 32, kShort = 5, kStrong = SuffixDrafter::LONG_ORDER, kSure = 2 * SuffixDrafter::LONG_ORDER;
    // the rows a copy behind `match` gets with plenty of room: what the solo loop and a slot's window ask
    const auto rows = [&](const WideCopy& w, int match, bool greedy, bool constrained) {
        return SuffixDrafter::lookup_rows(kNeural, kLookup, 1000, greedy, constrained, w.cap(kNeural, kLookup, match));
    };
    const auto copied = [&](WideCopy& w, int match, int t, int accepted) { w.observe(kNeural, kLookup, true, match, t, accepted); };
    const auto plain = [&](WideCopy& w) { w.observe(kNeural, kLookup, false, 0, kNeural, 1); };
    {   // A copied span of code: a long exact match earns a trial; only its verified continuation earns the full width.
        SuffixDrafter index(3, 64, 256);
        for (int i = 0; i < 64; ++i) index.append(i);
        for (int i = 0; i < 24; ++i) index.append(i);
        WideCopy w;
        DraftPolicy policy(16, 0.03, false, 0.0);
        const float chance[] = {0.98f, 0.98f, 0.98f};
        int32_t proposal[15];
        for (int expected : {8, 16}) {
            const int k = index.propose(15, proposal);
            const int match = index.last_match();
            const int width = w.borrowed_rows(4, 16, k + 1, match);
            const auto pick = policy.choose_window(chance, 3, width - 1, match, true);
            check(pick.lookup && pick.t == expected, "resident lookup grows through eight to sixteen rows against MTP");
            w.observe(4, 16, true, match, width, width - 1, true);
            policy.observe(true, width, width - 1, match, 0.0, true);
            for (int j = 0; j < width; ++j) index.append((int32_t) index.size() - 64);
        }
        check(w.borrowed_rows(4, 16, 16, kShort) == 4 && w.borrowed_rows(4, 16, 3, kStrong) == 4,
              "short matches and tails no wider than the neural window cannot borrow");
        for (int t = 5; t < 16; ++t) {
            check(w.borrowed_rows(4, 16, t, kStrong) == t && w.borrowed_rows(4, t, 16, 0) == t,
                  "earned copies use the exact prefix within room and verifier limits");
        }
        w.observe(4, 16, true, kStrong, 16, 1, true);
        check(w.borrowed_rows(4, 16, 16, kStrong) == 4 && w.borrowed_rows(4, 16, 16, 0) == 4,
              "an early mismatch cools both borrowed sources");
    }
    {
        WideCopy w;
        for (int t : {4, 5, 6, 7}) {
            check(w.borrowed_rows(4, 16, t, kStrong) == t && w.borrowed_rows(4, t, 16, 0) == t,
                  "the first trial also fits partial prefixes");
            w.observe(4, 16, true, kStrong, t, t - 1, true);
        }
        check(w.borrowed_rows(4, 16, 16, kStrong) == 8, "shorter successes cannot skip the eight-row trial");
        check(w.borrowed_rows(4, 16, 16, 0) == 8, "a periodic copy tests eight rows before borrowing sixteen");
        w.observe(4, 16, true, 0, 8, 6, true);
        check(w.borrowed_rows(4, 16, 16, 0) == 16 && w.borrowed_rows(4, 8, 16, 0) == 8,
              "a late series mismatch earns the next width only if already mapped");
    }
    {
        WideCopy w;
        for (int t : {4, 9, 12, 15, 16}) w.observe(4, 16, true, 0, t, t - 1, true);
        for (int t : {6, 8}) w.observe(4, 16, false, 0, t, t - 1, true);
        check(w.series_rate() == 0.75 && w.borrowed_rows(4, 16, 16, 0) == 8,
              "neural, unearned and grammar-forced windows neither train nor promote series");
        w.observe(4, 16, true, kSure, 8, 7, true);
        check(w.series_rate() == 0.75 && w.borrowed_rows(4, 16, 16, 0) == 16,
              "a suffix earns width without training periodic acceptance");
        w.observe(4, 16, true, 0, 16, 2, true);
        check(w.series_rate() == 5.0 / 7.0, "a broken series tests just the accepted prefix and first miss");
        for (int i = 0; i < WideCopy::kCooldown; ++i) {
            check(w.borrowed_rows(4, 16, 16, kSure) == 4 && w.borrowed_rows(4, 16, 16, 0) == 4,
                  "even the longest suffix waits after a borrowed sixteen-row miss");
            w.observe(4, 16, true, kSure, 4, 3, true);
        }
        check(w.borrowed_rows(4, 16, 16, 0) == 8, "recovery starts with a double-width trial");
        w.observe(4, 16, true, 0, 8, 7, true);
        check(w.series_rate() == 12.0 / 14.0 && w.borrowed_rows(4, 32, 32, kSure) == 16,
              "a full trial adds seven hits and earns four times the neural width");
        w.observe(4, 32, true, kSure, 16, 15, true);
        check(w.borrowed_rows(4, 32, 32, kSure) == 16, "a larger mapping never grants an eightfold borrowed width");
        w.observe(4, 16, true, kSure, 8, 0, true);
        check(w.borrowed_rows(4, 16, 16, kSure) == 4, "a borrowed eight-row miss also blocks very long suffixes");
        WideCopy solo;
        copied(solo, 0, 16, 15);
        check(solo.series_rate() == 0.75, "solo copies do not train borrowed series acceptance");
    }
    {
        WideCopy w;
        w.observe(4, 16, true, 0, 5, 4, true);
        check(w.series_rate() == 7.0 / 8.0 && w.borrowed_rows(4, 16, 16, 0) == 8,
              "a short series trains its tested drafts without earning sixteen rows");
        w.observe(4, 16, true, kStrong, 8, 7, true);
        w.observe(4, 16, true, 0, 13, 4, true);
        check(w.series_rate() == 11.0 / 13.0 && w.borrowed_rows(4, 16, 16, kSure) == 4,
              "a partial wide miss counts one rejection and cools both sources");
        const auto recover = [&] {
            for (int i = 0; i < WideCopy::kCooldown; ++i) w.observe(4, 16, false, 0, 4, 0, true);
        };
        recover();
        check(w.borrowed_rows(4, 16, 16, kSure) == 8, "a partial miss requires a new double-width trial");
        w.observe(4, 16, true, 0, 7, 6, true);
        for (int i = 0; i < WideCopy::kSeriesMisses; ++i) {
            check(w.borrowed_rows(4, 16, 6, 0) == 6, "a clean partial series resets the miss streak");
            w.observe(4, 16, true, 0, 6, 1, true);
            recover();
        }
        check(w.borrowed_rows(4, 16, 6, 0) == 4 && w.borrowed_rows(4, 16, 6, kStrong) == 6,
              "repeated partial series misses disable series but leave suffixes eligible");
    }
    {
        DraftPolicy p(16, 0.03, false, 0.0);
        p.observe(true, 4, 2, 12, 0.0);   // q = (4 * 0.93 + 2) / 7: six rows win, four and eight lose
        const float chance[] = {0.83f, 0.83f, 0.83f};
        const auto solo = p.choose_window(chance, 3, 7, 12);
        const auto fixed = p.choose(4, 7, 12);
        check(solo.lookup && solo.t == 6 && fixed.lookup && fixed.t == 6,
              "six lookup rows beat both neural rates even when four and eight would lose");
    }
    for (const bool grammar : {false, true}) {   // sampled alone, sampled under a grammar
        WideCopy w;
        check(rows(w, kShort, false, grammar) == kNeural, "a request starts at the neural width");
        check(rows(w, kStrong, false, grammar) == 8, "a strong match starts at 8 rows");
        int t = kNeural;
        bool doubles = true;
        for (const int next : {8, 16, 32, 32}) {
            copied(w, kShort, t, t - 1);
            t = rows(w, kShort, false, grammar);
            doubles = doubles && t == next;
        }
        check(doubles, "copies that hold double the width up to the verifier's");
        copied(w, kShort, 32, 2);
        check(rows(w, kShort, false, grammar) == kNeural, "a wide miss goes back to the neural width at once");
        check(rows(w, kStrong, false, grammar) == kNeural, "a strong match waits for the cooldown too");
        check(rows(w, kSure, false, grammar) == 16, "a match of twice LONG_ORDER goes through, at half the width");
        plain(w);
        check(rows(w, kShort, false, grammar) == kNeural, "the cooldown lasts two rounds");
        plain(w);
        check(rows(w, kShort, false, grammar) == 16, "after it the copy goes on at half the width");
        copied(w, kShort, 16, 4);   // 4 of 15: under 0.35
        plain(w);
        plain(w);
        check(rows(w, kShort, false, grammar) == 8, "a low acceptance halves the width again");
    }
    {
        WideCopy w;
        check(rows(w, kShort, true, true) == kNeural && rows(w, kStrong, true, true) == 8, "greedy under a grammar ramps the same way");
        check(rows(w, kShort, true, false) == kLookup, "greedy and unconstrained: the whole width at once");
    }
    {
        WideCopy w;
        copied(w, kStrong, 8, 6);   // t - 2
        check(rows(w, kShort, false, false) == 16, "a clean strong start doubles from its own width");
        copied(w, kShort, 16, 8);   // neither clean nor a miss
        check(rows(w, kShort, false, false) == 16, "a middling round leaves the width");
        copied(w, kShort, 16, 1);
        copied(w, kShort, kNeural, 3);
        check(rows(w, kShort, false, false) == kNeural, "a short clean copy does not end the cooldown early");
        copied(w, kSure, kNeural, 3);
        check(rows(w, kShort, false, false) == 16, "a long match that holds does");
    }
    {
        WideCopy w;
        copied(w, kShort, 2, 0);
        copied(w, kShort, 2, 1);
        check(rows(w, kShort, false, false) == kNeural, "a window of two rows proves nothing");
        copied(w, kShort, kNeural, 0);
        check(rows(w, kStrong, false, false) == 8, "a miss at the neural width costs no cooldown");
    }
    {
        WideCopy w;
        check(w.series_cap(kNeural, kLookup) == 16, "a series starts at 16 rows");
        copied(w, 0, 16, 15);
        check(w.series_cap(kNeural, kLookup) == 32, "a series that holds doubles");
        const auto miss = [&] {
            copied(w, 0, 16, 1);
            const bool waits = w.series_cap(kNeural, kLookup) == kNeural;
            plain(w);
            plain(w);
            return waits;
        };
        check(miss() && miss() && w.series_cap(kNeural, kLookup) == 16, "a series that breaks off waits, then tries again");
        copied(w, 0, 16, 15);   // the count starts over
        check(miss() && miss() && w.series_cap(kNeural, kLookup) > kNeural, "a series that holds clears the misses before it");
        check(miss() && w.series_cap(kNeural, kLookup) == kNeural, "three misses in a row end the request's wide series");
        copied(w, kShort, kNeural, 3);
        check(rows(w, kShort, false, false) == 8 && w.series_cap(kNeural, kLookup) == kNeural, "copies behind a match go on without them");
    }
    {
        WideCopy same;
        copied(same, 32, 8, 7);
        check(same.cap(8, 8, 32) == 8 && same.series_cap(8, 8) == 8 && same.cap(1, 1, 32) == 1,
              "a verifier no wider than the drafter's window has no wide copies");
    }
    {   // greedy copies that always hold say nothing about sampled ones
        DraftPolicy p(DraftPolicy::kMaxT);
        const double prior = p.lookup_rate(30, true);
        for (int i = 0; i < 60; ++i) p.observe(true, 16, 15, 30, cost(16));
        check(p.lookup_rate(30) > 0.99 && p.lookup_rate(30, true) == prior, "a greedy streak leaves the sampled rate alone");
        for (int i = 0; i < 60; ++i) p.observe(true, 16, 1, 30, cost(16), true);
        check(p.lookup_rate(30, true) < 0.6 && p.lookup_rate(30) > 0.99, "sampled misses leave the greedy rate alone");
        check(p.choose(4, 31, 30).t > p.choose(4, 31, 30, true).t, "each kind's window follows its own rate");
        const float ch[3] = {0.5f, 0.5f, 0.5f};
        check(p.choose_window(ch, 3, 31, 30).t > p.choose_window(ch, 3, 31, 30, true).t, "against stated chances too");
    }
    {   // a tree of 15 drafts, then a copy of 31 tokens behind a long match that goes on otherwise
        constexpr int kTree = 16, kCopy = 31, kMatch = 30;
        const auto resident = [](int t) { return 10.0 + 0.2 * t; };   // a row costs little: every weight is on the card
        DraftPolicy p(DraftPolicy::kMaxT);
        for (int i = 0; i < 20; ++i) p.observe(false, kTree, 5, 0, resident(kTree));   // the text before the copy
        for (int i = 0; i < 20; ++i) p.observe(true, kCopy + 1, kCopy, kMatch, resident(kCopy + 1));
        const auto takes = [&](bool parts) { return p.choose(kTree, kCopy, kMatch, false, parts).lookup; };
        check(takes(true) && takes(false), "a tree that broke off gives way to a long match");
        p.observe(false, kTree, kTree - 1, 0, resident(kTree));
        check(!takes(true) && p.choose(kTree, kCopy, kMatch, false, true).t == kTree, "one that held keeps its window where the copy parts from it");
        check(takes(false), "a copy that goes on as the tree does still widens the window");
        check(p.choose(kTree, kCopy, kMatch, true, true).lookup == p.choose(kTree, kCopy, kMatch, true, false).lookup,
              "sampled choose() ignores parts so parting from a tree never shifts the odds");
        p.observe(true, kCopy + 1, kCopy, kMatch, resident(kCopy + 1));
        check(!takes(true), "a copy between them does not change that");
        p.observe(false, kTree, kTree - 2, 0, resident(kTree));
        check(takes(true), "the next tree that breaks off gives way again");
    }
    {   // Causal window/choose_window/window_with_tail remove lookahead bias under sampling.
        const auto exact_p0 = [](bool test0, bool test1) {
            const double p[2] = {0.5, 0.5};
            const double q[2] = {0.9, 0.1};
            const bool t[2] = {test0, test1};
            const double r0 = std::max(0.0, p[0] - q[0]);
            const double r1 = std::max(0.0, p[1] - q[1]);
            const double res0 = r0 / (r0 + r1);
            double out = 0.0;
            for (int d = 0; d < 2; ++d) {
                if (t[d]) {
                    const double a = std::min(1.0, p[d] / q[d]);
                    out += q[d] * (a * (d == 0 ? 1.0 : 0.0) + (1.0 - a) * res0);
                } else {
                    out += q[d] * p[0];
                }
            }
            return out;
        };
        DraftPolicy pol(8, 0.05, /*timed=*/true, /*off_card_share=*/0.0, /*stabilize_width=*/false);
        const double nl_ms[8] = {10.0, 13.5, 14.0, 18.0, 22.0, 26.0, 30.0, 34.0};
        for (int r = 0; r < 20; ++r)
            for (int t = 1; t <= 8; ++t) pol.observe_cost(t, nl_ms[t - 1]);
        const float hi[2] = {0.30f, 0.99f};
        const float lo[2] = {0.30f, 0.01f};
        const int w_hi_old = pol.window(hi, 2, false), w_lo_old = pol.window(lo, 2, false);
        check(w_hi_old == 3 && w_lo_old == 1 && std::fabs(exact_p0(w_hi_old >= 2, w_lo_old >= 2) - 0.55) < 1e-12,
              "lookahead window() rescues draft 0 (P=0.55)");
        const int w_hi_new = pol.window(hi, 2, true), w_lo_new = pol.window(lo, 2, true);
        check(w_hi_new == 1 && w_lo_new == 1 && std::fabs(exact_p0(w_hi_new >= 2, w_lo_new >= 2) - 0.50) < 1e-12,
              "causal window() stops left-to-right (P=0.50)");
        check(pol.window_with_tail(hi, 1, 2) == 1 && pol.window_with_tail(lo, 1, 2) == 1,
              "window_with_tail keeps causal neural prefix");
        DraftPolicy tail_pol(11, 0.03, /*timed=*/false, /*off_card_share=*/1.0, /*stabilize_width=*/false);
        const float tail_ok[6] = {0.97f, 0.97f, 0.97f, 0.97f, 0.97f, 0.97f};
        check(tail_pol.window_with_tail(tail_ok, 4, 6) == 7, "window_with_tail adds tail when all neural drafts pass");

        DraftPolicy res(11, 0.03, /*timed=*/false, /*off_card_share=*/0.0, /*stabilize_width=*/false);
        const float lk_hi[10] = {0.50f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        const float lk_lo[10] = {0.50f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
        const auto old_a = res.choose_window(lk_hi, 10, 2, 8, true, false);
        const auto old_b = res.choose_window(lk_lo, 10, 2, 8, true, false);
        check(!old_a.lookup && old_b.lookup && std::fabs(exact_p0(!old_a.lookup, !old_b.lookup) - 0.55) < 1e-12,
              "lookahead choose_window() flips lookup choice (P=0.55)");
        const auto new_a = res.choose_window(lk_hi, 10, 2, 8, true, true);
        const auto new_b = res.choose_window(lk_lo, 10, 2, 8, true, true);
        check(new_a.lookup == new_b.lookup && std::fabs(exact_p0(!new_a.lookup, !new_b.lookup) - 0.50) < 1e-12,
              "causal choose_window() agrees regardless of later drafts (P=0.50)");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
