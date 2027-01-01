#include "peer_balance.hpp"
#include "residency.hpp"

#include <array>
#include <cstdio>
#include <limits>

using namespace basalt::models::mistral5::asym;

int main() {
    int failures = 0;
    const auto test = [&](bool ok, const char* message) {
        if (!ok) {
            std::printf("FAIL %s\n", message);
            ++failures;
        }
    };
    test(median({1, 200, 2}) == 2 && median({4, 3, 2}) == 3, "one slow sample");
    test(median({1, 0, 2}) == 0 && median({1, std::numeric_limits<float>::quiet_NaN(), 2}) == 0,
         "invalid calibration is unusable");
    Profile p{};
    p.local = 100;
    p.split = {108, 107, 105, 104, 103, 99};
    test(!p.choose(false) && !p.choose(true), "prefer local on a slow link or a marginal win");
    p.split = {92, 82, 77, 80, 90, 99};
    test(p.choose(false) == 3072 && p.choose(true) == 3072, "interior minimum");
    p.split = {91, 87, 83, 82, 81, 80};
    test(p.choose(false) == 4608 && p.choose(true) == 3584, "keep helper headroom on routed blocks");
    p.split = {81, 0, 0, 0, 0, 0};
    test(p.choose(false) == 2048, "one size fits");
    p.local = 0;
    test(p.choose(false) == 0, "missing local reference");
    for (int i = 0; i < cuts; ++i) {
        Profile q{};
        q.local = 100;
        q.split[i] = 50;
        test(q.choose(false) == cut(i) && q.choose(true) == cut(i), "every supported boundary");
        test(cut(i) % 16 == 0 && cut(i) >= 2048 && cut(i) <= 4608, "aligned suffix");
        test(output_width(cut(i)) >= input && output_width(cut(i)) >= cut(i), "shared output fits both operations");
        const auto bytes = helper_bytes(cut(i));
        test(fit(bytes) == cut(i) && fit(bytes - 1) == (i ? cut(i - 1) : 0), "budget boundary");
    }
    for (int mib = -1; mib <= 2048; ++mib) {
        const auto free = helper_bytes(cut(3));
        const int chosen = capacity(mib, free);
        test(chosen <= cut(3) && (chosen == 0 || helper_bytes(chosen) <= (size_t(mib) << 20)),
             "never exceed the configured budget or the available bytes");
    }
    test(!capacity(-1, ~size_t(0)) && !capacity(600, ~size_t(0)) && capacity(1280, ~size_t(0)) == 4608,
         "small and large reservations");
    test(fit(0) == 0 && fit(~size_t(0)) == 4608, "no unsigned wraparound");
    test(!use_helper(0, 10) && !use_helper(10, 0) && use_helper(100, 91), "dense selection");
    Balance b;
    b.choices[0] = {4608, 4096, true};
    b.add({4608, 2560, true});
    b.add({});
    for (int target : {1, 2, 0, 1}) {
        int completed = 0;
        for (int n = 0; n < 300 && !completed; ++n) {
            const int arm = b.select();
            if (b.measuring()) completed = b.observe(arm, arm == target ? 6.0f : 7.0f);
        }
        test(completed && b.winner == target, "adapt to a change in helper load");
    }
    Balance stable;
    stable.choices[0] = b.choices[0];
    stable.add(b.choices[0]);
    stable.add(b.choices[1]);
    stable.add({});
    test(stable.used == 3, "deduplicate choices");
    int measured = 0;
    for (int n = 0; n < 100; ++n) {
        const int arm = stable.select();
        if (!stable.measuring()) continue;
        test(arm != 2, "no full local capture without pressure");
        test(!stable.observe(arm, std::numeric_limits<float>::quiet_NaN()), "ignore invalid replay");
        // A better median without five paired wins must not trigger a move.
        const float alternate = measured / 2 < 4 ? 5.f : 9.f;
        ++measured;
        if (stable.observe(arm, arm ? alternate : 7.f)) break;
    }
    test(measured == 14 && stable.winner == 0, "avoid flapping");
    test(stable.middle(0) == 7.f && stable.middle(1) == 5.f, "all seven pairs count during a two-profile sweep");
    test(stable.sample[0][0] == 7.f && stable.sample[1][0] == 5.f, "no unmeasured samples in either median");
    Balance reject;
    reject.choices[0] = b.choices[0];
    reject.add(b.choices[1]);
    reject.add({});
    reject.winner = 1;
    reject.delay = 0;
    reject.evaluating = 3;
    for (int i = 0; i < 21; ++i) {
        const int arm = reject.select();
        reject.observe(arm, arm == 0 ? 97.f : (arm == 1 ? 100.f : 96.f));
    }
    test(reject.winner == 0, "a rejected local plan must not mask a qualifying shared plan");
    Balance mixed;
    mixed.choices[0] = b.choices[0];
    mixed.add(b.choices[1]);
    mixed.delay = 0;
    for (int i = 0; i < 13; ++i) {
        const int arm = mixed.select(123);
        mixed.observe(arm, arm ? 5.f : 7.f);
    }
    test(mixed.select(124) == 0 && !mixed.measuring() && mixed.tick == 0, "discard an incomplete sweep on a new graph shape");
    for (int i = 0; i < 30; ++i) {
        const int arm = mixed.select(124);
        if (mixed.measuring() && mixed.observe(arm, arm ? 7.f : 5.f)) break;
    }
    test(mixed.winner == 0 && mixed.middle(0) == 5.f && mixed.middle(1) == 7.f, "only matching graph shapes count");
    b.disabled = true;
    test(b.select() == 0 && !b.measuring(), "capture pressure keeps the base plan");
    Balance staged({4608, 4096, true}, 2560);
    test(staged.used == 4 && staged.choices[1].routed == 2560 && staged.choices[2].plain == 4608 &&
             !staged.choices[2].routed && staged.choices[2].dense && !staged.choices[3].active(),
         "keep plain and dense work before trying the fully local graph");
    test(Balance({4608, 2048, true}, 0).used == 3 && Balance({0, 4096, false}, 2560).used == 3 &&
             Balance({0, 0, true}, 0).used == 2 && Balance({}, 0).used == 1,
         "missing cuts and duplicate local plans need no extra graphs");
    const auto sweep = [&](int count, std::array<float, 4> times, int expected, uint64_t key = 123) {
        int visits[Balance::limit]{};
        for (int n = 0; n < 300; ++n) {
            const int arm = staged.select(key);
            if (!staged.measuring()) continue;
            if (arm < 0 || arm >= count) {
                test(false, "unexpected graph capture");
                return;
            }
            ++visits[arm];
            if (!staged.observe(arm, times[arm])) continue;
            for (int i = 0; i < count; ++i) test(visits[i] == Balance::repeats, "complete paired sweep");
            test(staged.winner == expected && staged.winner < staged.evaluating, "retain the winner in the next sweep");
            return;
        }
        test(false, "sweep did not finish");
    };
    sweep(2, {100, 101}, 0);
    sweep(2, {100, 97}, 1);
    sweep(3, {100, 97, 94}, 2);
    sweep(4, {100, 99, 96, 92}, 2);  // Local misses its larger margin.
    sweep(3, {100, 99, 91}, 2);
    sweep(4, {100, 97, 91, 80}, 3);
    sweep(4, {70, 95, 96, 100}, 0);
    sweep(2, {100, 90}, 1);
    sweep(2, {90, 100}, 0, 124);  // Pressure from another shape cannot trigger a new capture.
    for (int arm = 0; arm < Balance::limit; ++arm) {
        using namespace basalt::models::mistral5;
        const auto key = single_window_graph_key(65536, true, 4, 4, 2, true, arm);
        test(single_window_graph_keys(key) == 65536 && ((key >> 18) & 3) == unsigned(arm), "independent graph key");
    }
    if (!failures) std::puts("peer projection plan passed");
    return failures ? 1 : 0;
}
