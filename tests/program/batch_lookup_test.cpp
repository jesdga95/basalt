// tests/program/batch_lookup_test.cpp - joint neural and copied prefix planning (CPU).
#include "program/serve/batch_lookup.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int run_batch_lookup_test() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        if (!ok) ++failures;
    };
    using basalt::program::serve::DraftCost;
    using basalt::program::serve::LookupOffer;
    using basalt::program::serve::plan_lookups;
    const auto fitted = [](double fixed, double per_row) {
        DraftCost cost;
        for (int i = 0; i < 64; ++i) {
            const int rows = 1 + i % 32;
            cost.observe(rows, fixed + per_row * rows);
        }
        return cost;
    };
    const DraftCost cheap = fitted(10.0, 0.005), costly = fitted(1.0, 1.0), moderate = fitted(10.0, 0.4);
    constexpr LookupOffer copy{4, 4.0, 16, 0.95};
    const auto unchanged = [&](const DraftCost& cost, int cap) {
        LookupOffer pair[] = {copy, copy};
        plan_lookups(cost, pair, 4, cap, 0);
        return pair[0].rows == 4 && pair[1].rows == 4 && !pair[0].copy && !pair[1].copy;
    };
    check(unchanged(DraftCost{}, 32), "lookups wait for calibrated costs");
    check(unchanged(costly, 32), "expensive verification keeps ordinary windows");
    check(unchanged(cheap, 8), "a saturated batch keeps both windows when neither can spare a row");
    LookupOffer marginal[] = {{4, 1.95, 8, 0.5}};
    plan_lookups(cheap, marginal, 4, 8, 0);
    check(marginal[0].rows == 4 && !marginal[0].copy, "a small positive gain does not clear the rate margin");
    LookupOffer neural_only[] = {{1, 1.0, 2, 0.85, {0, 1, 1.8, 2.4}}};
    plan_lookups(cheap, neural_only, 3, 3, 0);
    check(neural_only[0].rows == 1 && !neural_only[0].copy,
          "a faster neural-only optimum leaves ordinary scheduling intact even when a shorter copy wins at its width");
    LookupOffer joint[] = {{1, 1.0, 2, 0.85, {0, 1, 1.8, 2.4}}, {1, 1.0, 4, 1.0}};
    plan_lookups(cheap, joint, 3, 7, 0);
    check(joint[0].rows == 3 && !joint[0].copy && joint[1].rows == 4 && joint[1].copy,
          "a winning copy can widen alongside a neural prefix beyond its ordinary width");

    bool dense = true;
    for (int width = 2; width <= 16; ++width) {
        LookupOffer tail[] = {{1, 1.0, width, 0.95}};
        plan_lookups(cheap, tail, 4, 16, 0);
        dense = dense && tail[0].rows == width && tail[0].copy;
    }
    check(dense, "every eligible copied tail through sixteen rows can be verified without rounding");
    for (size_t first : {0u, 3u}) {
        LookupOffer tied[] = {copy, copy};
        plan_lookups(cheap, tied, 4, 15, first);
        check(tied[first % 2].rows == 8 && tied[1 - first % 2].rows == 7 && tied[0].copy && tied[1].copy,
              "equal diminishing returns split the budget and rotate the odd row");
    }
    for (double chance : {0.49999999, 0.5, 0.50000001}) {
        LookupOffer close[] = {{2, 1.5, 2, chance}, {1, 1.0, 4, 1.0}};
        plan_lookups(cheap, close, 4, 6, 0);
        check(close[0].rows == 2 && close[0].copy == (chance > 0.5) && close[1].rows == 4 && close[1].copy,
              "a winning batch switches a same-width source only for a strictly better copy");
    }
    LookupOffer mixed[] = {{1, 1.0, 0, 0.0}, {3, 2.5, 7, 1.0}, {4, 4.0, 16, 0.5}};
    plan_lookups(cheap, mixed, 4, 32, 0);
    check(mixed[0].rows == 1 && mixed[1].rows == 7 && mixed[2].rows == 4 && !mixed[0].copy && mixed[1].copy &&
              !mixed[2].copy, "only the profitable nonleader widens, within its tail limit");
    std::vector<LookupOffer> full(basalt::kernels::kWindowSegsMax, {1, 1.0, 0, 0.0});
    full.back() = {1, 1.0, 8, 1.0};
    plan_lookups(cheap, full, 4, basalt::kernels::kWindowSegsMax + 7, 0);
    check(full.back().rows == 8 && full.front().rows == 1, "the last segment can spend spare rows in a full segment table");

    constexpr LookupOffer donor{4, 2.5, 0, 0.0, {0, 1, 1.9, 2.4}};
    constexpr LookupOffer receiver{4, 4.0, 16, 1.0};
    const DraftCost bounded = fitted(4.0, 1.0);
    LookupOffer perfect[] = {receiver};
    plan_lookups(bounded, perfect, 4, 16, 0);
    const double deadline = 1.5 * bounded.round_ms(4);
    check(perfect[0].copy && bounded.round_ms(perfect[0].rows) <= deadline &&
              bounded.round_ms(perfect[0].rows + 1) > deadline,
          "even perfect copies stop at the last row within the 50% round-time budget");
    LookupOffer saturated[] = {donor, receiver};
    plan_lookups(cheap, saturated, 4, 8, 0);
    check(saturated[0].rows == 3 && !saturated[0].copy && saturated[1].rows == 5 && saturated[1].copy,
          "at the cap a shorter neural prefix can fund a copy without sacrificing the donor's progress");
    LookupOffer protected_pair[] = {donor, receiver};
    plan_lookups(moderate, protected_pair, 4, 16, 0);
    // At nine rows, 3+6 breaks the donor's rate floor and 4+5 buys only 0.1 token for an extra row.
    check(2.4 / moderate.round_ms(9) < 2.5 / moderate.round_ms(8) / 1.05 &&
              7.4 / moderate.round_ms(8) > 7.5 / moderate.round_ms(9) &&
              protected_pair[0].rows == 3 && protected_pair[1].rows == 5 && protected_pair[1].copy,
          "the fastest fair pair gives up one neural row but does not also lengthen the round");
    DraftCost draft_bound = moderate;
    draft_bound.observe_draft(20.0);
    LookupOffer amortized[] = {donor, receiver};
    plan_lookups(draft_bound, amortized, 4, 16, 0);
    check(amortized[0].rows == 4 && amortized[1].rows > 5 && amortized[1].copy,
          "shared draft time counts toward the round's latency budget");

    // Enumerate both windows independently of the allocator. At four rows the ordinary source beats either
    // copy; anything shorter cannot preserve even the minimum yield of four ordinary tokens / 1.05.
    DraftCost nonlinear;
    nonlinear.set_experts(64, 4);
    for (int rows = 1; rows <= 32; ++rows) nonlinear.observe(rows, 5.0 + 0.3 * rows + 0.04 * nonlinear.uniq(rows));
    const auto yield = [](int rows, double p) { return rows == 4 ? 4.0 : (1.0 - std::pow(p, rows)) / (1.0 - p); };
    bool optimal = true;
    const DraftCost* models[] = {&moderate, &nonlinear};
    for (const DraftCost* model : models) {
        const DraftCost& cost = *model;
        const double ordinary = cost.round_ms(8);
        for (int cap = 9; cap <= 32; ++cap) {
            double best = 1.03 * 8.0 / ordinary;
            int left = 4, right = 4;
            for (int a = 4; a <= 16; ++a) {
                for (int b = 4; b <= 16 && a + b <= cap; ++b) {
                    const double ms = cost.round_ms(a + b);
                    const double x = yield(a, 0.90), y = yield(b, 0.83);
                    const double allowance = ms > 1.05 * ordinary ? 1.0 : 1.05;
                    if (ms > 1.5 * ordinary || std::min(x, y) / ms * allowance < 4.0 / ordinary) continue;
                    if ((x + y) / ms <= best) continue;
                    best = (x + y) / ms;
                    left = a;
                    right = b;
                }
            }
            LookupOffer paced[] = {{4, 4.0, 16, 0.90}, {4, 4.0, 16, 0.83}};
            plan_lookups(cost, paced, 4, cap, 0);
            optimal = optimal && paced[0].rows == left && paced[1].rows == right && paced[0].copy == (left > 4) &&
                      paced[1].copy == (right > 4);
        }
    }
    check(optimal, "linear and nonlinear costs select the fastest fair pair under every cap and the 50% time bound");
    return failures ? 1 : 0;
}
