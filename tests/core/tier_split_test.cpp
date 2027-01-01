// tests/core/tier_split_test.cpp - peer placement by layer blocks or by sharing each layer, and split RAM budgets.
#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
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
    // several second cards: each owns a contiguous block of layers, larger blocks first
    {
        const PeerBlocks b3 = split_layers(40, 3);
        CHECK((b3.lo == std::vector<int>{0, 14, 27}) && (b3.hi == std::vector<int>{14, 27, 40}));
        const PeerBlocks b1 = split_layers(40, 1);
        CHECK((b1.lo == std::vector<int>{0}) && (b1.hi == std::vector<int>{40}));
        const PeerBlocks bb = split_layers(3, 3);
        CHECK((bb.lo == std::vector<int>{0, 1, 2}) && (bb.hi == std::vector<int>{1, 2, 3}));
        const PeerBlocks b2 = split_layers(40, 2);
        CHECK((b2.lo == std::vector<int>{0, 20}) && (b2.hi == std::vector<int>{20, 40}));
        const PeerBlocks b4 = split_layers(40, 4);
        CHECK((b4.lo == std::vector<int>{0, 10, 20, 30}) && (b4.hi == std::vector<int>{10, 20, 30, 40}));

        const int layers[] = {0, 13, 14, 26, 27, 39}, owners[] = {0, 0, 1, 1, 2, 2};
        for (int i = 0; i < 6; ++i) CHECK(owner_of(b3, layers[i]) == owners[i]);

        // the uniform per-layer count is the smallest any card holds for ITS block, never card 0's alone
        const uint64_t blob = (6430000ull + 255) / 256 * 256, reserve = 600ull << 20;
        const std::vector<uint64_t> rooms{15000000000ull, 15000000000ull, 12000000000ull};   // the last card binds, not card 0
        const std::vector<uint64_t> blocks{14 * blob, 13 * blob, 13 * blob};
        uint64_t want = ~0ull;
        for (size_t c = 0; c < rooms.size(); ++c) want = std::min<uint64_t>(want, (rooms[c] - reserve) / blocks[c]);
        CHECK(uniform_peer_slots(rooms, blocks, reserve, 384) == (int) std::min<uint64_t>(want, 384));
        CHECK(want < (rooms[0] - reserve) / blocks[0]);   // so a card-0-only sizing would be caught here
        CHECK(uniform_peer_slots({15000000000ull, reserve, 14000000000ull}, blocks, reserve, 384) == 0);
        CHECK(uniform_peer_slots(rooms, {blob, blob, blob}, reserve, 384) == 384);   // capped at the layer's experts

        // one card holding every layer is the single second card's count: min((room - reserve) / one_each, n_expert), 0 at or under the reserve
        const uint64_t one_each = 40 * blob, R = 15405465600ull;
        CHECK(uniform_peer_slots({R}, {one_each}, reserve, 384) == (int) std::min<uint64_t>((R - reserve) / one_each, 384));
        CHECK(uniform_peer_slots({reserve}, {one_each}, reserve, 384) == 0);

        // a card's local slots are dense and distinct; their sum is the global slot count (n_layers * homes_peer)
        for (const PeerBlocks* b : {&b1, &b2, &b3, &b4}) {
            const int hp = 7;
            int total = 0;
            for (size_t c = 0; c < b->lo.size(); ++c) {
                const int span = (b->hi[c] - b->lo[c]) * hp;
                std::vector<int> seen((size_t) span, 0);
                for (int l = b->lo[c]; l < b->hi[c]; ++l)
                    for (int n = 0; n < hp; ++n) {
                        const int32_t s = local_slot(*b, hp, l, n);
                        CHECK(s >= 0 && s < span);
                        if (s >= 0 && s < span) ++seen[(size_t) s];
                    }
                for (int v : seen) CHECK(v == 1);
                total += span;
            }
            CHECK(total == 40 * hp);
        }
    }

    // blocks sized to each card's room (split_by_bytes): the uniform homes a contiguous split can give, at its best
    {
        auto rnd = [](uint64_t b) { return (b + 255) / 256 * 256; };
        auto block_bytes = [](const std::vector<uint64_t>& lb, const PeerBlocks& b) {
            std::vector<uint64_t> out;
            for (size_t c = 0; c < b.lo.size(); ++c) {
                uint64_t s = 0;
                for (int l = b.lo[c]; l < b.hi[c]; ++l) s += lb[(size_t) l];
                out.push_back(s);
            }
            return out;
        };
        // the best uniform homes over EVERY contiguous split into n non-empty blocks (brute force, small cases)
        auto best = [&](const std::vector<uint64_t>& lb, const std::vector<uint64_t>& room, uint64_t res, int ne) {
            const int L = (int) lb.size(), n = (int) room.size();
            int top = 0;
            std::vector<int> cut((size_t) n + 1, 0);
            cut[(size_t) n] = L;
            std::function<void(int, int)> rec = [&](int c, int at) {
                if (c == n - 1) {
                    if (L - at < 1) return;
                    cut[(size_t) c] = at;
                    PeerBlocks b;
                    for (int k = 0; k < n; ++k) { b.lo.push_back(cut[(size_t) k]); b.hi.push_back(cut[(size_t) k + 1]); }
                    top = std::max(top, uniform_peer_slots(room, block_bytes(lb, b), res, ne));
                    return;
                }
                cut[(size_t) c] = at;
                for (int nx = at + 1; nx <= L - (n - 1 - c); ++nx) {
                    cut[(size_t) c + 1] = nx;
                    rec(c + 1, nx);
                }
            };
            if (n == 1) {
                PeerBlocks b{{0}, {L}};
                return uniform_peer_slots(room, block_bytes(lb, b), res, ne);
            }
            rec(0, 0);
            return top;
        };
        auto valid = [](const PeerBlocks& b, int L) {
            bool ok = !b.lo.empty() && b.lo[0] == 0 && b.hi.back() == L;
            for (size_t c = 0; c < b.lo.size(); ++c) ok = ok && b.hi[c] > b.lo[c] && (c == 0 || b.lo[c] == b.hi[c - 1]);
            return ok;
        };
        const uint64_t reserve = 600ull << 20, card = 15405465600ull;   // one card's room after its buffers

        // (a) equal layers, equal cards: as good as the best contiguous split, every card used
        {
            const std::vector<uint64_t> lb(12, rnd(9000000));
            const std::vector<uint64_t> room(3, card);
            int h = -1;
            const PeerBlocks b = split_by_bytes(lb, room, reserve, 384, h);
            CHECK(valid(b, 12) && b.lo.size() == 3);
            CHECK(h == best(lb, room, reserve, 384));
            CHECK(uniform_peer_slots(room, block_bytes(lb, b), reserve, 384) == h);   // (g)
        }
        // (b) the UD-IQ2_XXS pack's layer sizes (its experts.layout): beats the count split, and the
        //     card holding the late (bigger) layers takes fewer of them than the first card
        {
            const uint64_t ud[40] = {8478720, 8017920, 7649280, 7649280, 7649280, 8017920, 8017920, 8017920, 8017920, 8017920,
                                     9861120, 9861120, 9861120, 9861120, 9861120, 9861120, 9861120, 9861120, 9861120, 9861120,
                                     10598400, 10598400, 10598400, 10598400, 10598400, 12072960, 12072960, 12072960, 12072960, 12072960,
                                     12072960, 12072960, 12072960, 12072960, 12072960, 11335680, 11335680, 11335680, 11335680, 11335680};
            std::vector<uint64_t> lb;
            for (uint64_t v : ud) lb.push_back(rnd(v));
            const std::vector<uint64_t> room(3, card);
            int h = -1;
            const PeerBlocks b = split_by_bytes(lb, room, reserve, 384, h);
            const PeerBlocks bc = split_layers(40, 3);
            const int hc = uniform_peer_slots(room, block_bytes(lb, bc), reserve, 384);
            CHECK(valid(b, 40) && b.lo.size() == 3);
            CHECK(h > hc);
            CHECK(b.hi[2] - b.lo[2] < b.hi[0] - b.lo[0]);
            CHECK(uniform_peer_slots(room, block_bytes(lb, b), reserve, 384) == h);
            std::printf("  UD-IQ2_XXS on 3 equal cards: count split %d homes, byte split %d (blocks %d/%d/%d)\n", hc, h,
                        b.hi[0] - b.lo[0], b.hi[1] - b.lo[1], b.hi[2] - b.lo[2]);
        }
        // (c) a small card among big ones gets fewer layers
        {
            const std::vector<uint64_t> lb(20, rnd(9000000));
            const std::vector<uint64_t> room{card, 8000000000ull, card};
            int h = -1;
            const PeerBlocks b = split_by_bytes(lb, room, reserve, 384, h);
            CHECK(valid(b, 20));
            CHECK(b.hi[1] - b.lo[1] < b.hi[0] - b.lo[0] && b.hi[1] - b.lo[1] < b.hi[2] - b.lo[2]);
            CHECK(h == best(lb, room, reserve, 384));
        }
        // (d) one card holding every layer is the single second card's slots_in
        {
            const std::vector<uint64_t> lb(40, rnd(9861120));
            uint64_t one_each = 0;
            for (uint64_t v : lb) one_each += v;
            int h = -1;
            const PeerBlocks b = split_by_bytes(lb, {card}, reserve, 384, h);
            CHECK(valid(b, 40) && b.lo.size() == 1);
            CHECK(h == (int) std::min<uint64_t>((card - reserve) / one_each, 384));
        }
        // (e) a card at or under its reserve: no homes; and more cards than layers: no homes
        {
            int h = -1;
            split_by_bytes(std::vector<uint64_t>(10, rnd(9000000)), {card, reserve, card}, reserve, 384, h);
            CHECK(h == 0);
            h = -1;
            split_by_bytes(std::vector<uint64_t>(2, rnd(9000000)), {card, card, card}, reserve, 384, h);
            CHECK(h == 0);
        }
        // (f) asymmetric peer reserves
        {
            const std::vector<uint64_t> lb(6, 100);
            const std::vector<uint64_t> room = {1000, 1000};
            int h_uniform = -1, h_per_peer = -1;
            split_by_bytes(lb, room, 500, 10, h_uniform);
            const PeerBlocks bp = split_by_bytes(lb, room, std::vector<uint64_t>{100, 500}, 10, h_per_peer);
            CHECK(h_uniform == 1 && h_per_peer == 2 && bp.lo[0] == 0 && bp.hi[0] == 4 && bp.lo[1] == 4 && bp.hi[1] == 6);
            int h_zero = -1, h_extra = -1;
            split_by_bytes(lb, room, std::vector<uint64_t>{0, 0}, 10, h_zero);
            split_by_bytes(lb, room, std::vector<uint64_t>{100, 500, 9999}, 10, h_extra);
            CHECK(h_zero == 3 && h_extra == h_per_peer);
        }
        // (g) optimal against brute force on seeded small cases
        {
            uint64_t seed = 12345;
            auto next = [&seed] { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return seed >> 33; };
            for (int it = 0; it < 200; ++it) {
                const int L = 4 + (int) (next() % 7), n = 2 + (int) (next() % 3);
                if (n > L) continue;
                std::vector<uint64_t> lb, room;
                for (int l = 0; l < L; ++l) lb.push_back(rnd(5000000 + next() % 9000000));
                for (int c = 0; c < n; ++c) room.push_back(reserve + 2000000000ull + (uint64_t) (next() % 14000000000ull));
                int h = -1;
                const PeerBlocks b = split_by_bytes(lb, room, reserve, 384, h);
                const int want = best(lb, room, reserve, 384);
                CHECK(h == want);
                CHECK(h == 0 || (valid(b, L) && uniform_peer_slots(room, block_bytes(lb, b), reserve, 384) == h));
            }
        }
    }

    // 41 layers of 512 experts of 4.59 MB over one to three second cards of 14.4 GB with RAM for every expert: the blocks cover
    // every layer once and the homes follow the room
    {
        const uint64_t blob = (4591616 + 255) / 256 * 256, reserve = 600ull << 20, room = 14400ull << 20;
        const std::vector<uint64_t> lb(41, blob);
        int prev = 0;
        for (int cards = 1; cards <= 3; ++cards) {
            int h = 0;
            const PeerBlocks b = split_by_bytes(lb, std::vector<uint64_t>((size_t) cards, room), reserve, 512, h);
            CHECK(b.lo.size() == (size_t) cards && b.lo[0] == 0 && b.hi.back() == 41);
            for (int c = 1; c < cards; ++c) CHECK(b.lo[(size_t) c] == b.hi[(size_t) c - 1]);
            CHECK(h > prev);   // each card adds second-card homes
            prev = h;
            const Homes hm = plan_homes(512, 0, h, 512, -1);
            CHECK(hm.main == 0 && hm.peer == h && hm.peer + hm.ram + hm.file == 512 && hm.file == 0);
        }
        const Homes full = plan_homes(512, 0, 512, 512, -1);
        CHECK(full.peer == 512 && full.ram == 0);
        // admission at k = 2 on a miss stream: the second miss of an expert admits it
        uint16_t u = 0;
        CHECK(!count_use(u, 2) && count_use(u, 2));
    }

    // compact_peer_slots: exact 256B-aligned per-expert peer sizing across single/multi-peer topologies
    {
        const uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
        // Ground-truth hand-calculated case: 2 layers, 10 experts/layer, rank offset = 2.
        // Experts r=2..9 have sizes: r=2..5 are 4 MiB, r=6..9 are 8 MiB (max_blob = 12 MiB for r=0..1).
        // Per-step costs across 2 layers: steps 0..3 cost 8 MiB each (cum: 8, 16, 24, 32 MiB);
        // steps 4..7 cost 16 MiB each (cum: 48, 64, 80, 96 MiB).
        std::vector<std::vector<uint64_t>> rb(2, std::vector<uint64_t>(10, 4 * MiB));
        for (int l = 0; l < 2; ++l) {
            rb[l][0] = rb[l][1] = 12 * MiB;
            for (int r = 6; r < 10; ++r) rb[l][r] = 8 * MiB;
        }
        const PeerBlocks b1 = split_layers(2, 1);
        const std::vector<int> off2 = {2, 2};
        const uint64_t res = 10 * MiB;
        // Exact 48 MiB usable + 64B read_past -> 5 experts/layer (4*8 + 1*16 = 48 MiB); 1 byte less -> 4 experts/layer.
        CHECK(compact_peer_slots(b1, rb, off2, {res + 48 * MiB + 64}, {res}, 10) == 5);
        CHECK(compact_peer_slots(b1, rb, off2, {res + 48 * MiB + 63}, {res}, 10) == 4);
        // Uniform max_blob (12 MiB * 2 = 24 MiB/slot) would only fit 48 / 24 = 2 slots/layer, vs. 5 compact.
        CHECK(uniform_peer_slots({res + 48 * MiB + 64}, {24 * MiB}, res, 10) == 2);
        // Huge card caps cleanly at n_expert - rank_offset = 10 - 2 = 8 (never exceeds available experts).
        CHECK(compact_peer_slots(b1, rb, off2, {64 * GiB}, {res}, 10) == 8);
        // Below reserve -> 0.
        CHECK(compact_peer_slots(b1, rb, off2, {res}, {res}, 10) == 0);

        // Multi-topology sweep (40 layers, 384 experts, mixed 10.7 MiB hot / 7.5 MiB mid / 6.0 MiB cold):
        std::vector<std::vector<uint64_t>> ds_rb(40, std::vector<uint64_t>(384, 6 * MiB));
        for (int l = 0; l < 40; ++l) {
            for (int r = 0; r < 24; ++r) ds_rb[l][r] = 11000000ull;   // ~10.49 MiB (unaligned, tests 256B rounding)
            for (int r = 24; r < 120; ++r) ds_rb[l][r] = 7500000ull;
            for (int r = 120; r < 384; ++r) ds_rb[l][r] = 6000000ull;
        }
        const uint64_t max_b_aligned = (11000000ull + 255) / 256 * 256;
        const std::vector<uint64_t> lb40(40, max_b_aligned);
        const uint64_t peer_res = 600 * MiB + 448 * MiB;
        const std::vector<int> ds_off(40, 20);
        // Single peer across 8 / 12 / 16 / 24 / 32 / 48 / 96 GB cards: compact >= uniform, bounded by 384 - 20 = 364.
        int prev_c = -1;
        for (uint64_t gb : {8ull, 12ull, 16ull, 24ull, 32ull, 48ull, 96ull}) {
            const uint64_t room = gb * GiB - 512 * MiB;
            int uni_h = 0;
            const PeerBlocks b = split_by_bytes(lb40, {room}, peer_res, 384, uni_h);
            const int comp_h = compact_peer_slots(b, ds_rb, ds_off, {room}, {peer_res}, 384);
            CHECK(comp_h >= uni_h);
            CHECK(comp_h <= 384 - 20);
            CHECK(comp_h >= prev_c);
            if (gb >= 12 && gb <= 32) CHECK(comp_h > uni_h);
            prev_c = comp_h;
        }
        // Asymmetric 3-GPU (1 main + 2 peers: 32 GB + 8 GB) via split_by_bytes: both peers fit compact >= uniform.
        {
            const std::vector<uint64_t> rooms = {31 * GiB, 7 * GiB};
            int uni_h = 0;
            const PeerBlocks ba = split_by_bytes(lb40, rooms, peer_res, 384, uni_h);
            CHECK(ba.lo.size() == 2 && ba.hi[0] - ba.lo[0] > ba.hi[1] - ba.lo[1]);
            const int comp_h = compact_peer_slots(ba, ds_rb, ds_off, rooms, {peer_res, peer_res}, 384);
            CHECK(comp_h > uni_h && comp_h <= 364);
        }
    }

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
        // A resident slot and a spare keep the smaller stage's RAM cache active.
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
