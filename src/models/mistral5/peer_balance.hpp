#pragma once
#include "peer_plan.hpp"

namespace basalt::models::mistral5::asym {

// A small set of immutable graph shapes. Compare whole replayed windows of the same width.
// Profile zero is the startup winner. Other profiles reduce contention or keep all work local.
struct Balance {
    static constexpr int limit = 3, repeats = 7;
    Division choices[limit]{};
    int used = 1, winner = 0, current = 0;
    int delay = 16, tick = 0;
    float sample[limit][repeats]{};
    bool disabled = false;

    void add(Division d) {
        for (int i = 0; i < used; ++i)
            if (d.plain == choices[i].plain && d.routed == choices[i].routed && d.dense == choices[i].dense) return;
        if (used < limit) choices[used++] = d;
    }

    bool measuring() const { return !disabled && used > 1 && !delay; }

    int select() {
        if (disabled || used < 2) return 0;
        if (delay > 0) {
            --delay;
            if (delay > 0) return current = winner;
        }
        // Rotate the order so one profile does not always pay the first-window cost.
        int round = tick / used, i = tick % used;
        return current = (round & 1) ? used - 1 - i : i;
    }

    float middle(int i) const { return sample[i][repeats / 2]; }
    bool observe(int profile, float ms) {
        if (!measuring() || current != profile || !(ms > 0) || !std::isfinite(ms)) return false;
        sample[profile][tick / used] = ms;
        if (++tick < used * repeats) return false;
        for (int i = 0; i < used; ++i) std::sort(sample[i], sample[i] + repeats);
        int best = winner;
        for (int i = 0; i < used; ++i)
            if (middle(i) < middle(best)) best = i;
        if (middle(best) < 0.985f * middle(winner)) winner = best;
        tick = 0;
        delay = 160;
        return true;
    }
};
}  // namespace basalt::models::mistral5::asym
