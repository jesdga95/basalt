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

    if (g_fail) return 1;
    std::printf("tier_split_test: ok\n");
    return 0;
}
