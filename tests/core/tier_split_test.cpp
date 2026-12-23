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

    // speeds from probe times: the fastest is 1, the others 1 / (time ratio to the nearest eighth), within the band all equal,
    // anything unusable means nothing is known
    {
        const std::vector<double> s = peer_speeds({0.010, 0.021});
        CHECK(s.size() == 2 && s[0] == 1.0 && std::fabs(s[1] - 1.0 / 2.125) < 1e-12);
        const std::vector<double> flip = peer_speeds({0.021, 0.010});
        CHECK(flip.size() == 2 && flip[0] == s[1] && flip[1] == 1.0);
        const std::vector<double> near = peer_speeds({0.010, 0.0113});   // 13% apart: noise, not a difference
        CHECK(near.size() == 2 && near[0] == 1.0 && near[1] == 1.0);
        CHECK(peer_speeds({0.010, 0.0116})[1] < 1.0);
        CHECK(peer_speeds({}).empty() && peer_speeds({0.01, 0.0}).empty() && peer_speeds({0.01, -1.0}).empty());
        CHECK(peer_speeds({0.01, std::nan("")}).empty() && peer_speeds({0.01, HUGE_VAL}).empty());
    }

    // the deal by speed: exact slot counts, dense `at`, the fast card takes the hottest ranks, the same deal every time
    {
        auto check_shape = [&](const PeerSplit& s, const std::vector<int>& per) {
            int total = 0;
            for (int p : per) total += p;
            CHECK(s.on() && s.total() == total && s.per == per);
            std::vector<int> got(per.size(), 0);
            for (int n = 0; n < s.total(); ++n) {
                CHECK(s.card[(size_t) n] < per.size());
                CHECK(s.at[(size_t) n] == got[s.card[(size_t) n]]);   // each card takes its slots in order
                ++got[s.card[(size_t) n]];
            }
            CHECK(got == per);
        };
        auto load = [&](const PeerSplit& s, size_t c) {   // the work a card has, on the pick curve the deal assumes
            double w = 0;
            for (int n = 0; n < s.total(); ++n)
                if (s.card[(size_t) n] == c) w += 1.0 / (n + kPeerPickHead);
            return w;
        };
        const std::vector<int> per = {16, 24};
        const PeerSplit fast0 = split_homes_by_speed(per, {1.0, 0.5});   // card 0 twice as fast, with room for 16 ranks
        check_shape(fast0, per);
        for (int n = 0; n < 16; ++n) CHECK(fast0.card[(size_t) n] == 0);   // its slots fill with the hottest ranks
        for (int n = 16; n < 40; ++n) CHECK(fast0.card[(size_t) n] == 1);
        const PeerSplit fast1 = split_homes_by_speed(per, {0.5, 1.0});   // the faster card is the one with 24 slots
        check_shape(fast1, per);
        CHECK(fast1.card[0] == 1 && fast1.card[1] == 1 && fast1.card[2] == 1);
        CHECK(load(fast1, 1) > load(fast1, 0));   // and it carries the larger share of the work
        // slot shares would give the slower card the work of a larger share of the ranks; the deal by speed never makes the
        // longest pole longer than that does
        const PeerSplit slots = split_homes(per);
        auto pole = [&](const PeerSplit& s, double s0, double s1) { return std::max(load(s, 0) / s0, load(s, 1) / s1); };
        CHECK(pole(fast0, 1.0, 0.5) <= pole(slots, 1.0, 0.5) + 1e-12);
        CHECK(pole(fast1, 0.5, 1.0) <= pole(split_homes(per), 0.5, 1.0) + 1e-12);
        // equal speeds (any value, any room): the deal by slot share, exactly as split_homes
        for (const std::vector<int>& room : {per, std::vector<int>{100, 100}, std::vector<int>{154, 252}, std::vector<int>{3, 40}}) {
            for (double s : {1.0, 0.5}) {
                const PeerSplit eq = split_homes_by_speed(room, {s, s});
                const PeerSplit old = split_homes(room);
                CHECK(eq.card == old.card && eq.at == old.at && eq.per == old.per);
            }
        }
        CHECK(peer_speeds_equal({1.0, 1.0}) && peer_speeds_equal({0.5}) && !peer_speeds_equal({1.0, 0.727}));
        // unequal speeds with equal slots: the faster card takes the hottest half and does not take the coldest
        const PeerSplit even = split_homes_by_speed({20, 20}, {1.0, 0.5});
        check_shape(even, {20, 20});
        for (int n = 0; n < 20; ++n) CHECK(even.card[(size_t) n] == 0);
        // a fast card with little room takes only the hottest few ranks
        const PeerSplit tiny = split_homes_by_speed({4, 36}, {1.0, 0.5});
        check_shape(tiny, {4, 36});
        for (int n = 0; n < 4; ++n) CHECK(tiny.card[(size_t) n] == 0);
        // three cards, one slower: counts still exact, never worse than split_homes
        auto pole_n = [&](const PeerSplit& s, const std::vector<int>& room, const std::vector<double>& sp) {
            double p = 0.0;
            for (size_t c = 0; c < room.size(); ++c)
                if (room[c] > 0) p = std::max(p, load(s, c) / sp[c]);
            return p;
        };
        const std::vector<int> three_per = {30, 20, 50};
        const std::vector<double> three_sp = {1.0, 0.5, 0.75};
        const PeerSplit three = split_homes_by_speed(three_per, three_sp);
        check_shape(three, three_per);
        CHECK(pole_n(three, three_per, three_sp) <= pole_n(split_homes(three_per), three_per, three_sp) + 1e-12);
        // three asymmetric cards with unequal speeds (fast card large, mid card small, slow card mid)
        const std::vector<int> asym_per = {120, 30, 80};
        const std::vector<double> asym_sp = peer_speeds({441.0, 520.0, 602.0});
        const PeerSplit asym = split_homes_by_speed(asym_per, asym_sp);
        check_shape(asym, asym_per);
        CHECK(pole_n(asym, asym_per, asym_sp) <= pole_n(split_homes(asym_per), asym_per, asym_sp) + 1e-12);
        // live capacities and swapped capacities with measured speeds {441, 602}
        const std::vector<double> pair_sp = peer_speeds({441.0, 602.0});
        for (const std::vector<int>& live_per : {std::vector<int>{168, 259}, std::vector<int>{154, 252}}) {
            const PeerSplit ls = split_homes_by_speed(live_per, pair_sp);
            check_shape(ls, live_per);
            for (int n = 0; n < live_per[0]; ++n) CHECK(ls.card[(size_t) n] == 0);
            for (int n = live_per[0]; n < ls.total(); ++n) CHECK(ls.card[(size_t) n] == 1);
            CHECK(pole(ls, pair_sp[0], pair_sp[1]) < pole(split_homes(live_per), pair_sp[0], pair_sp[1]));
        }
        // swapped {259, 168}: fast card has more slots than its speed share, so mandatory cold tail must be accounted for
        {
            const std::vector<int> swap_per = {259, 168};
            const PeerSplit sw = split_homes_by_speed(swap_per, pair_sp);
            const PeerSplit sw_base = split_homes(swap_per);
            check_shape(sw, swap_per);
            const double p_sw = pole(sw, pair_sp[0], pair_sp[1]);
            const double p_base = pole(sw_base, pair_sp[0], pair_sp[1]);
            double total_w = 0.0;
            for (int n = 0; n < sw.total(); ++n) total_w += 1.0 / (double) (n + kPeerPickHead);
            const double lb = total_w / (pair_sp[0] + pair_sp[1]);
            CHECK(p_sw < p_base);
            CHECK(p_sw < 0.844097);
            CHECK(p_sw <= lb * 1.0001);
            std::printf("swapped {259,168}: split_homes %.9f, by_speed %.9f, lb %.9f\n", p_base, p_sw, lb);
        }
        // swapped {252, 154}
        {
            const std::vector<int> swap154 = {252, 154};
            const PeerSplit sw = split_homes_by_speed(swap154, pair_sp);
            const PeerSplit sw_base = split_homes(swap154);
            check_shape(sw, swap154);
            double total_w = 0.0;
            for (int n = 0; n < sw.total(); ++n) total_w += 1.0 / (double) (n + kPeerPickHead);
            const double lb = total_w / (pair_sp[0] + pair_sp[1]);
            CHECK(pole(sw, pair_sp[0], pair_sp[1]) < pole(sw_base, pair_sp[0], pair_sp[1]));
            CHECK(pole(sw, pair_sp[0], pair_sp[1]) <= lb * 1.0001);
        }
        // exhaustive n=2, total=427 with {441, 602} speeds: never worse than split_homes for any split p0 in 1..426
        for (int p0 = 1; p0 < 427; ++p0) {
            const std::vector<int> room = {p0, 427 - p0};
            const PeerSplit s = split_homes_by_speed(room, pair_sp);
            const PeerSplit b = split_homes(room);
            check_shape(s, room);
            CHECK(pole(s, pair_sp[0], pair_sp[1]) <= pole(b, pair_sp[0], pair_sp[1]) + 1e-12);
        }
        // zero-capacity card is ignored and receives no ranks
        {
            const std::vector<int> zper = {0, 259, 168};
            const std::vector<double> zsp = {1.0, pair_sp[0], pair_sp[1]};
            const PeerSplit zs = split_homes_by_speed(zper, zsp);
            const PeerSplit zb = split_homes(zper);
            const PeerSplit two = split_homes_by_speed({259, 168}, pair_sp);
            check_shape(zs, zper);
            for (int n = 0; n < zs.total(); ++n) {
                CHECK(zs.card[(size_t) n] != 0);
                CHECK(zs.card[(size_t) n] == two.card[(size_t) n] + 1);
                CHECK(zs.at[(size_t) n] == two.at[(size_t) n]);
            }
            CHECK(pole_n(zs, zper, zsp) < pole_n(zb, zper, zsp));
        }
        // equal speeds with three cards (including a zero-capacity card) return exactly split_homes
        for (const std::vector<int>& room : {three_per, std::vector<int>{0, 259, 168}}) {
            const PeerSplit eq = split_homes_by_speed(room, {1.0, 1.0, 1.0});
            const PeerSplit old = split_homes(room);
            CHECK(eq.card == old.card && eq.at == old.at && eq.per == old.per);
        }
        // deterministic, and a trimmed deal is a prefix of it
        const PeerSplit again = split_homes_by_speed(per, {1.0, 0.5});
        CHECK(again.card == fast0.card && again.at == fast0.at);
        const PeerSplit cut = split_trim(fast0, 25);
        CHECK(cut.total() == 25 && std::equal(cut.card.begin(), cut.card.end(), fast0.card.begin()));
        // nothing known: the deal by slot shares, exactly as split_homes
        for (const std::vector<double>& none : {std::vector<double>{}, std::vector<double>{1.0}, std::vector<double>{1.0, 0.0},
                                                std::vector<double>{1.0, -0.5}, std::vector<double>{1.0, std::nan("")}}) {
            const PeerSplit f = split_homes_by_speed(per, none);
            CHECK(f.card == slots.card && f.at == slots.at && f.per == slots.per);
        }
        CHECK(!split_homes_by_speed({}, {}).on());
        CHECK(!split_homes_by_speed({0, 0}, {1.0, 1.0}).on());
    }

    if (g_fail) return 1;
    std::printf("tier_split_test: ok\n");
    return 0;
}
