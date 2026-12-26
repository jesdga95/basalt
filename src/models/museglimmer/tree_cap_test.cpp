// src/models/museglimmer/tree_cap_test.cpp - tree-cap bounds and throughput feedback.
#include "models/museglimmer/tree_cap.hpp"

#include <cmath>
#include <cstdio>

using namespace basalt::models::museglimmer;

namespace {
int fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
    std::fflush(stdout);
    fail += !ok;
}

void feed_block(TreeCapController& ctl, double rate, int accepted = 3, int offered = 5) {
    const double wall_ms = 4000.0 / rate;  // accepted + continuation = 4 tokens per window
    for (int i = 0; i < TreeCapController::kWindowSamples; ++i) {
        const int cap = ctl.current_cap();
        ctl.observe(TreeCapObservation{cap, accepted, offered, wall_ms * 0.2, wall_ms * 0.8});
    }
}
}  // namespace

int main() {
    check(tree_cap_valid_requested(0) && tree_cap_valid_requested(16) && tree_cap_valid_requested(40) &&
              tree_cap_valid_requested(64) && !tree_cap_valid_requested(128) && !tree_cap_valid_requested(8),
          "tree caps: auto or integer 16..64 are valid");
    check(tree_cap_resolve(0) == 32 && tree_cap_resolve(40) == 40 && tree_cap_clamp(100) == 64,
          "tree caps: auto starts at 32 and cap bounds clamp");
    check(tree_cap_offered(64, 16, 16) == 16 && tree_cap_offered(16, 16, 16) == 15 &&
              tree_cap_offered(32, 16, 3) == 3 && tree_cap_offered(0, 16, 16) == 0,
          "tree caps: offered drafts respect tree, window and pending bounds");
    const TreeCapObservation valid{32, 3, 5, 2.0, 8.0};
    check(tree_cap_tokens_advanced(valid) == 4 && tree_cap_rate(valid) == 400.0 &&
              tree_cap_acceptance(valid) == 0.6,
          "tree caps: rate uses accepted drafts plus continuation over cycle time");

    {
        TreeCapController ctl;
        for (int i = 0; i < TreeCapController::kWindowSamples - 1; ++i)
            ctl.observe(TreeCapObservation{ctl.current_cap(), 3, 5, 2.0, 8.0});
        check(ctl.current_cap() == 32 && ctl.take_events().empty(),
              "auto: uses the first 31 ordinary windows as baseline");
        ctl.observe(TreeCapObservation{ctl.current_cap(), 3, 5, 2.0, 8.0});
        auto events = ctl.take_events();
        check(TreeCapController::kWindowSamples == 32 && ctl.current_cap() == 28 && events.size() == 1 &&
                  events[0].windows == 32,
              "auto: first cap step follows 32 real windows");
    }
    {
        TreeCapController ctl;
        feed_block(ctl, 100.0);  // baseline at 32; next cap 28
        feed_block(ctl, 110.0);  // actual throughput improves; continue downward
        check(ctl.current_cap() == 24, "auto: keeps stepping when measured throughput improves");
    }
    {
        TreeCapController ctl;
        feed_block(ctl, 100.0);
        feed_block(ctl, 90.0);   // worse at 28; reverse and refine 4 -> 2
        check(ctl.current_cap() == 30, "auto: reverses and refines after measured regression");
    }
    {
        TreeCapController ctl;
        feed_block(ctl, 100.0);
        feed_block(ctl, 102.0);  // within 3%; prefer lower cap and refine
        check(ctl.current_cap() == 26, "auto: small differences refine toward lower cap");
    }
    {
        TreeCapController ctl;
        feed_block(ctl, 100.0);
        const int before_shift = ctl.current_cap();
        feed_block(ctl, 110.0, 5, 5);  // acceptance shift > 20 points
        check(ctl.current_cap() == before_shift,
              "auto: sharp acceptance shift rebaselines without changing cap");
        (void) ctl.take_events();  // drain the first block's event
        feed_block(ctl, 121.0, 5, 5);  // +10% vs the rebaselined block, not vs the pre-shift block
        auto events = ctl.take_events();
        check(ctl.current_cap() == before_shift - 4 && events.size() == 1 &&
                  std::abs(events.back().prior_rate - 165.0) < 1e-6 &&  // 5 accepted + continuation, not the nominal feed rate
                  std::abs(events.back().delta_pct - 10.0) < 1e-6,
              "auto: event delta compares against the rebaselined block");
    }
    {
        TreeCapController ctl;
        for (int i = 0; i < 200; ++i) feed_block(ctl, 100.0);
        check(ctl.current_cap() == 16, "auto: flat throughput settles at the lower bound");
    }
    {
        TreeCapController ctl;
        feed_block(ctl, 100.0);
        feed_block(ctl, 90.0);   // reverse toward larger caps (step 2)
        feed_block(ctl, 91.0);   // within 3%: refine, keeping the upward direction (step 1)
        check(ctl.current_cap() == 31, "auto: deadband refines in the current direction");
    }
    {
        TreeCapController ctl;
        feed_block(ctl, 100.0);
        feed_block(ctl, 90.0);   // reverse toward larger caps
        double rate = 90.0;
        for (int i = 0; i < 17; ++i) {  // +10% per block: keep direction and step 2
            rate *= 1.10;
            feed_block(ctl, rate);
        }
        check(ctl.current_cap() == 64, "auto: measured gains can reach the upper bound");
        feed_block(ctl, rate);  // tie at the upper boundary: stay, do not reverse
        check(ctl.current_cap() == 64, "auto: tie at the upper bound stays");
    }
    {
        TreeCapController ctl;
        ctl.observe(TreeCapObservation{32, 2, 5, 0.0, 0.0});
        ctl.observe(TreeCapObservation{16, 2, 5, 1.0, 1.0});
        check(ctl.current_cap() == 32, "auto: invalid and wrong-cap samples are ignored");
    }
    return fail != 0;
}
