// tests/core/tier_split_test.cpp - split second-card homes: every card holds a share of every layer.
#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <set>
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
    // counts: a block deal of 368 homes over 11 and 17 equal layers gives each card the most slots a layer that fit its bytes
    {
        const uint64_t u = 3 * 1024 * 1024;
        const std::vector<int> per = split_counts(368, {11 * u, 17 * u}, 28 * u);
        CHECK(per.size() == 2 && per[0] == 144 && per[1] == 223);
        for (size_t c = 0; c < per.size(); ++c) CHECK((uint64_t) per[c] * 28 * u <= 368ull * (c == 0 ? 11 : 17) * u);   // never more bytes
        const std::vector<int> one = split_counts(368, {28 * u}, 28 * u);   // one card with every layer: unchanged
        CHECK(one.size() == 1 && one[0] == 368);
        const std::vector<int> none = split_counts(0, {11 * u, 17 * u}, 28 * u);
        CHECK(none[0] == 0 && none[1] == 0);
        // unequal layers: the bytes decide, not the layer counts
        const std::vector<int> big = split_counts(100, {u, 3 * u}, 4 * u);
        CHECK(big[0] == 25 && big[1] == 75);
    }

    // the split: exact counts, a dense numbering on each card, deterministic, hot ranks shared out by weight
    {
        const std::vector<int> per = {144, 223};
        const PeerSplit s = split_homes(per);
        CHECK(s.on() && s.total() == 367);
        int got[2] = {0, 0};
        for (int n = 0; n < s.total(); ++n) {
            CHECK(s.at[(size_t) n] == got[s.card[(size_t) n]]);   // each card takes its slots in order
            ++got[s.card[(size_t) n]];
        }
        CHECK(got[0] == 144 && got[1] == 223);
        const PeerSplit again = split_homes(per);
        CHECK(again.card == s.card && again.at == s.at);
        // with the cards' slot shares as weights the hot ranks are shared in the slot proportion
        int hot0 = 0;
        for (int n = 0; n < 100; ++n) hot0 += s.card[(size_t) n] == 0;
        CHECK(hot0 >= 38 && hot0 <= 40);   // 144 / 367 = 39.2%
        // every card's local slots over all layers are unique and fill 0 .. layers * per - 1
        const int layers = 28;
        for (int c = 0; c < 2; ++c) {
            std::set<int32_t> seen;
            for (int l = 0; l < layers; ++l)
                for (int n = 0; n < s.total(); ++n)
                    if (s.card[(size_t) n] == c) seen.insert(s.local(l, n));
            CHECK((int) seen.size() == layers * per[(size_t) c]);
            CHECK(*seen.begin() == 0 && *seen.rbegin() == layers * per[(size_t) c] - 1);
        }
    }

    // weights move the hot ranks: a card weighted higher than its slot share takes more of the hottest, never more slots
    {
        const std::vector<int> per = {144, 223};
        const PeerSplit s = split_homes(per, {2.0 * 144, 223});
        int hot0 = 0;
        for (int n = 0; n < 100; ++n) hot0 += s.card[(size_t) n] == 0;
        CHECK(hot0 > 50 && hot0 < 62);   // 288 / 511 = 56%
        int all0 = 0;
        for (int n = 0; n < s.total(); ++n) all0 += s.card[(size_t) n] == 0;
        CHECK(all0 == 144);
        const PeerSplit z = split_homes(per, {0.0, -1.0});   // no usable weights: the slot shares
        CHECK(z.card == split_homes(per).card);
    }

    // single card: the split is the block deal's own numbering, layer * homes + n
    {
        const PeerSplit s = split_homes({368});
        const PeerBlocks b = split_layers(28, 1);
        bool same = s.total() == 368;
        for (int l = 0; l < 28 && same; ++l)
            for (int n = 0; n < 368; ++n)
                if (s.card[(size_t) n] != 0 || s.local(l, n) != local_slot(b, 368, l, n)) {
                    same = false;
                    break;
                }
        CHECK(same);
    }

    // a plan that keeps fewer homes keeps the first ranks' slots on the same cards
    {
        const PeerSplit s = split_homes({144, 223});
        const PeerSplit t = split_trim(s, 300);
        CHECK(t.total() == 300 && t.per[0] + t.per[1] == 300);
        bool same = true;
        for (int n = 0; n < 300; ++n) same = same && t.card[(size_t) n] == s.card[(size_t) n] && t.at[(size_t) n] == s.at[(size_t) n];
        CHECK(same);
        for (int c = 0; c < 2; ++c) {   // dense numbering still
            std::set<int32_t> seen;
            for (int l = 0; l < 5; ++l)
                for (int n = 0; n < t.total(); ++n)
                    if (t.card[(size_t) n] == c) seen.insert(t.local(l, n));
            CHECK((int) seen.size() == 5 * t.per[(size_t) c] && *seen.rbegin() == 5 * t.per[(size_t) c] - 1);
        }
        CHECK(!split_trim(s, 0).on());
        CHECK(split_trim(s, 1000).total() == s.total());
    }

    // compute balance on a skewed pick curve (decode picks per layer: the top 32 of 512 experts take 20.6%, 64 take 33.8%,
    // 128 take 53.9%, read as a piecewise-linear cumulative curve): the share of the peer ranks' picks each card sees
    {
        const double ranks[] = {0, 32, 64, 128, 512};
        const double cum[] = {0, 0.206, 0.338, 0.539, 1.0};
        auto picks = [&](int r) {   // probability of rank r (0-based)
            for (int i = 1; i < 5; ++i)
                if (r < ranks[i]) return (cum[i] - cum[i - 1]) / (ranks[i] - ranks[i - 1]);
            return 0.0;
        };
        auto share0 = [&](const PeerSplit& s) {
            double a = 0, all = 0;
            for (int n = 0; n < s.total(); ++n) {
                const double p = picks(83 + n);   // the peer homes start after the RAM-held head
                all += p;
                if (s.card[(size_t) n] == 0) a += p;
            }
            return a / all;
        };
        const std::vector<int> per = {144, 223};
        const double slot_share = 144.0 / 367.0;
        const double even = share0(split_homes(per));
        CHECK(std::fabs(even - slot_share) < 0.01);   // interleaved by slot share: its pick share is its slot share
        const double mild = share0(split_homes(per, {1.3 * 144, 223}));   // weighted 1.3x its slots
        const double hot = share0(split_homes(per, {1000.0 * 144, 223}));   // the hottest ranks first, then the other card
        CHECK(mild > even && hot > mild);                                    // more weight, more of the hot ranks
        CHECK(hot < 0.52);   // it holds 144 of 367 slots, so even the hottest 144 ranks leave the other card half the picks
        // time model, card 0 `speed` times faster per expert: the longer card's share of the work / its speed
        const double speed = 1.3;
        auto pole = [&](double s0) { return std::max(s0 / speed, 1.0 - s0); };
        CHECK(pole(hot) < pole(even));
        std::printf("peer pick share of card 0: by slots %.3f, 1.3x weight %.3f, hottest first %.3f; long pole %.3f -> %.3f\n", even,
                    mild, hot, pole(even), pole(hot));
    }

    // scale_share and split_ram_budgets: shared RAM pool across split stages
    {
        const uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
        // 64-bit overflow safety and exact bounds in scale_share
        CHECK(scale_share(100, 50, 0) == 0 && scale_share(0, 50, 100) == 0 && scale_share(100, 0, 100) == 0);
        CHECK(scale_share(100, 150, 100) == 100);
        CHECK(scale_share(UINT64_MAX, 1, 2) == UINT64_MAX / 2);
        CHECK(scale_share(UINT64_MAX, 2, 3) == (UINT64_MAX / 3) * 2);
        CHECK(scale_share(1ull << 62, 1ull << 61, 1ull << 62) == (1ull << 61));
        CHECK(scale_share((1ull << 62) + 9, (1ull << 61) + 3, (1ull << 62) + 9) == (1ull << 61) + 3);

        // Auto split on tight host RAM (50 GiB free across two 60 GiB stages): balanced split, neither stage starved
        const auto b_auto = split_ram_budgets({{60 * GiB, 200 * MiB}, {60 * GiB, 200 * MiB}}, 50 * GiB);
        CHECK(b_auto.size() == 2 && b_auto[0] == 25 * GiB && b_auto[1] == 25 * GiB);
        // Tight explicit budget (29 GiB with 8 GiB reserve): total capped at 29 GiB across both stages
        const auto b_29 = split_ram_budgets({{64 * GiB, 200 * MiB}, {64 * GiB, 200 * MiB}}, 29 * GiB);
        CHECK(b_29[0] + b_29[1] == 29 * GiB && b_29[0] == 29 * GiB / 2 && b_29[1] == 29 * GiB - b_29[0]);
        // Explicit 128 GiB budget cap across two 90 GiB stages: each gets 64 GiB, sum == 128 GiB (never 256 GiB)
        const auto b_128 = split_ram_budgets({{90 * GiB, 250 * MiB}, {90 * GiB, 250 * MiB}}, 128 * GiB);
        CHECK(b_128[0] == 64 * GiB && b_128[1] == 64 * GiB);
        // Zero-spill fit: exact demand returned with zero waste
        const auto b_fit = split_ram_budgets({{30 * GiB, 150 * MiB}, {45 * GiB, 200 * MiB}}, 120 * GiB);
        CHECK(b_fit[0] == 30 * GiB && b_fit[1] == 45 * GiB);
        // Asymmetric 0-demand: stage fitting in VRAM gets 0, sibling gets all needed RAM
        const auto b_asym = split_ram_budgets({{0, 200 * MiB}, {50 * GiB, 200 * MiB}}, 40 * GiB);
        CHECK(b_asym[0] == 0 && b_asym[1] == 40 * GiB);
        // 1-slot LRU floor (2 * one_each_ram) keeps small active stage above 0 LRU slots
        const auto b_floor = split_ram_budgets({{100 * GiB, 100 * MiB}, {500 * MiB, 100 * MiB}}, 20 * GiB);
        CHECK(b_floor[1] >= 200 * MiB && b_floor[0] + b_floor[1] == 20 * GiB && b_floor[0] <= 100 * GiB);
        // Zero and tiny room (< sum of 1-slot floors)
        const auto b_zero = split_ram_budgets({{10 * GiB, 100 * MiB}, {10 * GiB, 100 * MiB}}, 0);
        CHECK(b_zero[0] == 0 && b_zero[1] == 0);
        const auto b_empty = split_ram_budgets({{0, 100 * MiB}, {0, 100 * MiB}}, 10 * GiB);
        CHECK(b_empty[0] == 0 && b_empty[1] == 0);
        const auto b_tiny = split_ram_budgets({{10 * GiB, 200 * MiB}, {10 * GiB, 200 * MiB}}, 300 * MiB);
        CHECK(b_tiny[0] == 150 * MiB && b_tiny[1] == 150 * MiB);
        // Saturating either sum to UINT64_MAX must not make a budget of UINT64_MAX appear sufficient.
        for (uint64_t place : {uint64_t{0}, uint64_t{UINT64_MAX}}) {
            const auto b = split_ram_budgets({{UINT64_MAX, place}, {UINT64_MAX, place}}, UINT64_MAX);
            CHECK(b[1] == UINT64_MAX - b[0]);
        }
        // 3 and 4 stages: exact total conservation and per-stage bounds, including tight tail demand
        for (const std::vector<SplitRamStage>& stages : {
                 std::vector<SplitRamStage>{{40 * GiB, 100 * MiB}, {20 * GiB, 100 * MiB}, {60 * GiB, 100 * MiB}},
                 std::vector<SplitRamStage>{{10, 0}, {10, 0}, {1, 0}},
                 std::vector<SplitRamStage>{{30 * GiB, 80 * MiB}, {0, 80 * MiB}, {50 * GiB, 80 * MiB}, {20 * GiB, 80 * MiB}},
             }) {
            const uint64_t room = stages[0].demand_bytes == 10 ? 20 : 50 * GiB;
            const auto out = split_ram_budgets(stages, room);
            CHECK(out.size() == stages.size());
            uint64_t sum = 0;
            for (size_t i = 0; i < stages.size(); ++i) {
                CHECK(out[i] <= stages[i].demand_bytes);
                sum += out[i];
            }
            CHECK(sum == room);
        }
    }

    if (g_fail) return 1;
    std::printf("tier_split_test: ok\n");
    return 0;
}
