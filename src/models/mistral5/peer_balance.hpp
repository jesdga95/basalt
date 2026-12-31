#pragma once
#include "peer_plan.hpp"

#include <cstdint>

namespace basalt::models::mistral5::asym {

// A small set of immutable graph shapes. Compare whole replayed windows of the same width.
// Profile zero is the startup winner. Other profiles reduce contention or keep all work local.
struct Balance {
    static constexpr int limit = 3, repeats = 7;
    Division choices[limit]{};
    int used = 1, winner = 0, current = 0;
    int delay = 32, tick = 0, evaluating = 0;
    float sample[limit][repeats]{};
    uint64_t shape = 0;
    bool disabled = false;

    void add(Division d) {
        for (int i = 0; i < used; ++i)
            if (d.plain == choices[i].plain && d.routed == choices[i].routed && d.dense == choices[i].dense) return;
        if (used < limit) choices[used++] = d;
    }

    bool measuring() const { return !disabled && used > 1 && !delay; }

    int select(uint64_t key = 0) {
        if (disabled || used < 2) return 0;
        if (delay > 0) {
            --delay;
            if (delay > 0) return current = winner;
        }
        // Never compare different context buckets, residency or output head paths.
        // On repeated shape changes let the incumbent run before attempting a fresh sweep.
        if (tick && shape != key) {
            tick = 0;
            delay = 8;
            return current = winner;
        }
        shape = key;
        // Rotate the order so one profile does not always pay the first-window cost.
        // The fully local graph costs memory and time to capture. Probe it only after
        // observing pressure on the helper or when it is the only alternative.
        if (evaluating == 0) evaluating = std::min(used, 2);
        int round = tick / evaluating, i = tick % evaluating;
        return current = (round & 1) ? evaluating - 1 - i : i;
    }

    float middle(int i) const { return sample[i][repeats / 2]; }
    bool observe(int profile, float ms) {
        if (!measuring() || current != profile || !(ms > 0) || !std::isfinite(ms)) return false;
        sample[profile][tick / evaluating] = ms;
        if (++tick < evaluating * repeats) return false;
        int wins[limit]{};
        for (int i = 0; i < evaluating; ++i)
            for (int r = 0; r < repeats; ++r)
                wins[i] += sample[i][r] < sample[winner][r];
        for (int i = 0; i < evaluating; ++i) std::sort(sample[i], sample[i] + repeats);
        int best = winner;
        for (int i = 0; i < evaluating; ++i) {
            const float margin = choices[i].active() ? 0.98f : 0.95f;
            if (wins[i] >= 5 && middle(i) < margin * middle(winner) && middle(i) < middle(best)) best = i;
        }
        winner = best;
        const bool pressure = used == 3 && middle(1) < 0.95f * middle(0);
        evaluating = (pressure || winner == 2) ? used : std::min(used, 2);
        tick = 0;
        delay = pressure && winner != 2 ? 48 : 240;
        return true;
    }
};
}  // namespace basalt::models::mistral5::asym
