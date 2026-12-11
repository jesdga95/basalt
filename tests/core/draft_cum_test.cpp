// tests/core/draft_cum_test.cpp - cost-aware DraftRule guards, calibration, linear cost fit, and sequence reset (CPU only).
#include "basalt/core/draft_cum.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace basalt::core;
namespace {

int checks = 0;

void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: draft_cum: %s\n", label);
        std::exit(1);
    }
}

bool near(double a, double b, double tol) {
    return std::isfinite(a) && std::fabs(a - b) <= tol;
}

}  // namespace

int run_draft_cum_test() {
    const float probs_hi[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
    const float inf_f = std::numeric_limits<float>::infinity();
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const double inf_d = std::numeric_limits<double>::infinity();
    const double nan_d = std::numeric_limits<double>::quiet_NaN();

    // 1. Default zero-initialized rule (on == 0, cost == 0) must not divide by zero or accept drafts.
    {
        DraftRule zero{};
        check(DraftRuleAdapt::window(zero, probs_hi, 7, 8) == 1, "zero rule window returns 1");
        check(!DraftRuleAdapt::skip_drafts(zero, 8), "zero rule skip_drafts returns false");
        check(!draft_rule_keep(probs_hi, 0, zero), "zero rule keep returns false");

        DraftRule bad_c1{};
        bad_c1.on = 1.0f;
        for (int t = 2; t <= 8; ++t) bad_c1.cost[t] = 10.0f;
        for (int j = 0; j < kDraftRuleMax; ++j) bad_c1.hist[j] = 0.9f;
        check(DraftRuleAdapt::window(bad_c1, probs_hi, 7, 8) == 1, "cost[1]==0 returns 1");
        check(!draft_rule_keep(probs_hi, 0, bad_c1), "keep rejects cost[1]==0");

        bad_c1.cost[1] = 15.5f;
        bad_c1.cost[3] = 0.0f;
        check(DraftRuleAdapt::window(bad_c1, probs_hi, 7, 8) == 2, "mid-array cost==0 stops before zero entry");

        bad_c1.cost[3] = -1.0f;
        check(DraftRuleAdapt::window(bad_c1, probs_hi, 7, 8) == 2, "negative cost stops before bad entry");

        bad_c1.cost[3] = inf_f;
        check(DraftRuleAdapt::window(bad_c1, probs_hi, 7, 8) == 2, "infinite cost stops before bad entry");

        bad_c1.cost[3] = nan_f;
        check(DraftRuleAdapt::window(bad_c1, probs_hi, 7, 8) == 2, "NaN cost stops before bad entry");

        bad_c1.cost[0] = 0.0f;
        check(!DraftRuleAdapt::skip_drafts(bad_c1, 8), "skip_drafts rejects cost[0]==0");
        bad_c1.cost[0] = nan_f;
        check(!DraftRuleAdapt::skip_drafts(bad_c1, 8), "skip_drafts rejects NaN cost[0]");
    }

    // 2. observe_ms skips warm < 2 and ignores non-positive and non-finite round durations.
    {
        DraftRuleAdapt adapt{};
        adapt.observe_ms(2, 0.0);
        adapt.observe_ms(2, -12.0);
        adapt.observe_ms(2, nan_d);
        adapt.observe_ms(2, inf_d);
        adapt.observe_ms(2, -inf_d);
        check(adapt.warm[2] == 0 && adapt.n[2] == 0.0, "invalid round_ms ignored before warmup");

        adapt.observe_ms(2, 99.0);
        adapt.observe_ms(2, 99.0);
        check(adapt.warm[2] == 2 && adapt.n[2] == 0.0, "first two rounds skipped as warmup");

        adapt.observe_ms(2, 16.75);
        check(adapt.n[2] > 0.5 && near(adapt.ms[2], 16.75, 1e-6), "third round populates ms[t]");

        adapt.observe_ms(2, inf_d);
        adapt.observe_ms(2, nan_d);
        adapt.observe_ms(2, -1.0);
        check(std::isfinite(adapt.ms[2]) && near(adapt.ms[2], 16.75, 1e-6), "invalid round_ms cannot poison EMA");

        adapt.observe_ms(-1, 10.0);
        adapt.observe_ms(kDraftRuleMax + 2, 10.0);
    }

    // 3. hist and probability clamping prevent inf/NaN log-odds across boundary inputs.
    {
        const float lo = draft_rule_chance(0.0f, 0.0f);
        const float hi = draft_rule_chance(1.0f, 1.0f);
        const float nan_c = draft_rule_chance(nan_f, nan_f);
        const float oob_lo = draft_rule_chance(-2.0f, -1.0f);
        const float oob_hi = draft_rule_chance(3.0f, 2.0f);
        check(std::isfinite(lo) && lo > 0.0f && near(lo, draft_rule_chance(0.02f, 0.01f), 1e-6), "lower clamp");
        check(std::isfinite(hi) && hi < 1.0f && near(hi, draft_rule_chance(0.98f, 0.99f), 1e-6), "upper clamp");
        check(std::isfinite(nan_c) && near(nan_c, lo, 1e-6), "NaN clamped safely");
        check(near(oob_lo, lo, 1e-6) && near(oob_hi, hi, 1e-6), "out-of-range clamped to bounds");
        check(near(draft_cum_acc(DraftCumTable::Dflash2, nan_f), 0.12f, 1e-6), "DFlash2 NaN maps to lowest bin");
        check(near(draft_cum_acc(DraftCumTable::Mtp, nan_f), 0.12f, 1e-6), "MTP NaN maps to lowest bin");
        check(near(draft_cum_acc(DraftCumTable::Dflash2, -1.0f), 0.12f, 1e-6), "DFlash2 negative maps to lowest bin");
        check(near(draft_cum_acc(DraftCumTable::Mtp, -1.0f), 0.12f, 1e-6), "MTP negative maps to lowest bin");

        DraftRuleAdapt extreme_lo{}, extreme_hi{};
        for (int i = 0; i < 200; ++i) {
            extreme_lo.observe(4, 0);
            extreme_hi.observe(4, 4);
        }
        DraftRule r_lo{}, r_hi{};
        extreme_lo.fill(r_lo);
        extreme_hi.fill(r_hi);
        for (int j = 0; j < kDraftRuleMax; ++j) {
            check(r_lo.hist[j] >= 0.02f && r_lo.hist[j] <= 0.98f, "fill lower hist clamp");
            check(r_hi.hist[j] >= 0.02f && r_hi.hist[j] <= 0.98f, "fill upper hist clamp");
        }
    }

    // 4. Linear round cost 15.5 + 1.25 * (t - 1) (~8.06% marginal cost at t = 1).
    {
        DraftRuleAdapt adapt{};
        for (int t = 1; t <= 8; ++t) {
            const double dur = 15.5 + 1.25 * (t - 1);
            for (int rep = 0; rep < 6; ++rep) adapt.observe_ms(t, dur);
        }
        DraftRule r{};
        adapt.fill(r);
        check(r.on > 0.5f, "fill enables rule");
        for (int t = 1; t <= 8; ++t) {
            check(near(r.cost[t], 15.5 + 1.25 * (t - 1), 0.05), "linear cost fit matches samples");
        }
        // Single-draft break-even equals (cost[2] - cost[1]) / cost[1] = 1.25 / 15.5 ~= 0.08065.
        for (int j = 0; j < kDraftRuleMax; ++j) r.hist[j] = 0.08f;
        const float below[1] = {0.06f};
        const float above[1] = {0.12f};
        check(DraftRuleAdapt::window(r, below, 1, 8) == 1, "draft below ~8% marginal ratio rejected");
        check(DraftRuleAdapt::window(r, above, 1, 8) == 2, "draft above ~8% marginal ratio kept");

        // High-confidence stream keeps the full window up to cap.
        for (int j = 0; j < kDraftRuleMax; ++j) r.hist[j] = 0.94f;
        check(DraftRuleAdapt::window(r, probs_hi, 7, 8) == 8, "high-confidence sequence keeps full window");

        // Calibrated table uses draft_cum_acc directly so high unconditional hist does not extend weak drafts.
        const DraftCumTable df_table = DraftCumTable::Dflash2;
        for (int j = 0; j < kDraftRuleMax; ++j) r.hist[j] = 0.90f;
        const float mid[7] = {0.65f, 0.55f, 0.45f, 0.25f, 0.25f, 0.25f, 0.25f};
        const int w_raw = DraftRuleAdapt::window(r, mid, 7, 8);
        const int w_cal_hi = DraftRuleAdapt::window(r, mid, 7, 8, &df_table);
        for (int j = 0; j < kDraftRuleMax; ++j) r.hist[j] = 0.20f;
        const int w_cal_lo = DraftRuleAdapt::window(r, mid, 7, 8, &df_table);
        check(w_cal_hi == w_cal_lo, "calibrated DFlash2 window is independent of unconditional depth hist");
        check(w_cal_hi >= 2 && w_cal_hi < w_raw && w_cal_hi < 8, "calibrated DFlash2 window stops before weak tail");

        // Flatter prior_slope applies before timing variance establishes a regression slope.
        DraftRuleAdapt cold{};
        check(near(cold.cost(2, 0.08), 1.08, 1e-6), "prior_slope governs unmeasured round cost");
        for (int rep = 0; rep < 4; ++rep) cold.observe_ms(8, 26.0);
        DraftRule r_cold{};
        cold.fill(r_cold, 0.08);
        check(near(r_cold.cost[8] - r_cold.cost[7], 0.08 * 26.0 / (1.0 + 0.08 * 7.0), 1e-4),
              "prior_slope governs single-width fallback slope");
    }

    // 5. reset_sequence clears per-sequence attempts, accepts, and top1 while retaining learned timing.
    {
        DraftRuleAdapt adapt{};
        for (int rep = 0; rep < 4; ++rep) {
            adapt.observe_ms(1, 15.5);
            adapt.observe_ms(8, 24.25);
        }
        adapt.observe(4, 3);
        adapt.top1 = 0.88f;
        const double saved_c1 = adapt.cost(1);
        const double saved_c8 = adapt.cost(8);

        adapt.reset_sequence();
        check(adapt.top1 < 0.0f, "reset_sequence clears top1");
        for (int j = 0; j < kDraftRuleMax; ++j) {
            check(adapt.attempts[j] == 0.0f && adapt.accepts[j] == 0.0f, "reset_sequence zeroes survival counters");
        }
        check(adapt.warm[1] == 2 && adapt.warm[8] == 2, "reset_sequence keeps warmup counts");
        check(near(adapt.cost(1), saved_c1, 1e-9) && near(adapt.cost(8), saved_c8, 1e-9),
              "reset_sequence retains learned round-time line");
    }

    std::printf("draft_cum_test: %d checks passed\n", checks);
    return 0;
}
