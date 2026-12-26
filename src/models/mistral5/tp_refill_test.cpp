// src/models/mistral5/tp_refill_test.cpp - the experts a tensor-mode prompt's choices put on the cards (CPU only): empty slots
// fill by picks, then lookups, then the profile; a resident gives way only to a clear lead; random layers keep every slot
// filled, no expert twice and the total picks held never falling; the counts the windows go on from.
#include "models/mistral5/tp_refill.hpp"

#include <cstdio>
#include <numeric>
#include <random>
#include <set>

namespace {
using namespace basalt::models::mistral5;

constexpr uint8_t kRam = 2;
constexpr int kMargin = 2, kPeriod = 256;
int failures = 0;

void expect(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what);
    ++failures;
}

bool same(const std::vector<RefillMove>& got, const std::vector<RefillMove>& want) {
    return std::equal(got.begin(), got.end(), want.begin(), want.end(), [](const RefillMove& a, const RefillMove& b) {
        return a.expert == b.expert && a.card == b.card && a.victim == b.victim;
    });
}

int alternate(int i) { return i & 1; }

void test_fill_order() {
    const uint8_t owner[8] = {0, 1, kRam, kRam, kRam, kRam, kRam, kRam};
    const int32_t picks[8] = {500, 500, 3, 9, 3, 3, 0, 0};
    const uint16_t looks[8] = {0, 0, 1, 0, 4, 1, 0, 0};
    const int32_t ranked[8] = {7, 6, 5, 4, 3, 2, 1, 0};
    RefillLayer l{8, owner, picks, looks, ranked, {2, 3}};
    expect(same(plan_refill(l, 512, kMargin, kPeriod, alternate), {{3, 0, -1}, {4, 1, -1}, {5, 0, -1}, {2, 1, -1}, {7, 1, -1}}),
           "empty slots fill by picks, lookups, then the profile, on the other card once one is full");
    l.ranked = nullptr;
    l.empty[0] = l.empty[1] = 1;
    expect(same(plan_refill(l, 512, kMargin, kPeriod, alternate), {{3, 0, -1}, {4, 1, -1}}), "no profile: natural order");
    l.empty[0] = l.empty[1] = 0;
    expect(plan_refill(l, 512, kMargin, kPeriod, alternate).empty(), "well-chosen residents stay");
}

void test_swaps() {
    const uint8_t owner[6] = {0, 1, 0, kRam, kRam, kRam};
    const uint16_t looks[6] = {15, 0, 0, 0, 0, 0};
    // 1024 rows: a lead of 8 picks swaps, 7 does not
    const int32_t lead[6] = {10, 12, 90, 18, 19, 5};
    RefillLayer l{6, owner, lead, looks, nullptr, {0, 0}};
    expect(same(plan_refill(l, 1024, kMargin, kPeriod, alternate), {{4, 0, 0}}),
           "the most picked newcomer takes the least picked resident's slot, on that resident's card");
    const int32_t both[6] = {10, 10, 90, 18, 19, 5};
    l.picks = both;
    expect(same(plan_refill(l, 1024, kMargin, kPeriod, alternate), {{4, 1, 1}, {3, 0, 0}}),
           "equal picks: the resident with fewer lookups goes first");
    // a filled slot is not up for a swap in the same plan, and a few rows still need one pick more
    const int32_t few[6] = {1, 1, 1, 1, 1, 1};
    l.picks = few;
    expect(plan_refill(l, 1, kMargin, kPeriod, alternate).empty(), "equal picks never swap");
    const int32_t none[6] = {};
    l.picks = none;
    l.empty[1] = 2;
    expect(same(plan_refill(l, 0, kMargin, kPeriod, alternate), {{3, 1, -1}, {4, 1, -1}}), "no picks: only the empty slots fill");
}

void test_random_layers() {
    std::mt19937 rng(7);
    bool filled = true, once = true, own = true, gains = true, settled = true;
    for (int run = 0; run < 400; ++run) {
        const int n = 512, k = 10, rows = 1 + (int) (rng() % 4000);
        std::vector<uint8_t> owner((size_t) n);
        std::vector<int32_t> picks((size_t) n), ranked((size_t) n);
        std::vector<uint16_t> looks((size_t) n);
        std::iota(ranked.begin(), ranked.end(), 0);
        std::shuffle(ranked.begin(), ranked.end(), rng);
        for (uint8_t& o : owner) o = (uint8_t) (rng() % 4 < 2 ? rng() % 2 : kRam);
        for (uint16_t& x : looks) x = (uint16_t) (rng() % 16);
        for (int i = 0; i < rows * k; ++i) ++picks[std::min(rng() % n, rng() % n)];
        const int64_t in_ram = std::count(owner.begin(), owner.end(), kRam);
        RefillLayer l{n, owner.data(), picks.data(), looks.data(), ranked.data(), {(int) (rng() % 60), (int) (rng() % 60)}};
        const auto moves = plan_refill(l, refill_rows(picks.data(), n, k), kMargin, kPeriod, alternate);
        int into[2] = {0, 0};
        std::set<int> seen;
        std::vector<uint8_t> after = owner;
        for (const RefillMove& m : moves) {
            once = once && owner[(size_t) m.expert] == kRam && seen.insert(m.expert).second;
            if (m.victim < 0) {
                ++into[m.card];
            } else {
                own = own && owner[(size_t) m.victim] == m.card && seen.insert(m.victim).second;
                gains = gains && picks[(size_t) m.expert] > picks[(size_t) m.victim];
                after[(size_t) m.victim] = kRam;
            }
            after[(size_t) m.expert] = (uint8_t) m.card;
        }
        filled = filled && into[0] + into[1] == std::min<int64_t>(l.empty[0] + l.empty[1], in_ram) && into[0] <= l.empty[0] &&
                 into[1] <= l.empty[1];
        l.owner = after.data();
        l.empty[0] = l.empty[1] = 0;
        settled = settled && plan_refill(l, refill_rows(picks.data(), n, k), kMargin, kPeriod, alternate).empty();
    }
    expect(filled, "every empty slot is filled");
    expect(once, "an expert in RAM is copied once at most");
    expect(own, "a victim is a resident of the card and leaves once");
    expect(gains, "a swap always gains picks");
    expect(settled, "the same prompt again moves nothing");
}

void test_looks() {
    expect(refill_looks(12, 0, 255, kPeriod) == 12, "a short prompt halves nothing");
    expect(refill_looks(12, 0, 512, kPeriod) == 3, "lookups halve every period");
    expect(refill_looks(15, 0, 1 << 20, kPeriod) == 0, "a long prompt forgets the windows before it");
    expect(refill_looks(0, 40, 1024, kPeriod) == 10, "picks count per period of rows");
    expect(refill_looks(8, 1024, 1024, kPeriod) == basalt::core::policy::kLookCap, "the count stops at the cap");
    expect(refill_looks(5, 0, 0, kPeriod) == 5, "no rows change nothing");
    const int32_t picks[4] = {4, 3, 2, 1};
    expect(refill_rows(picks, 4, 2) == 5, "the rows behind a layer's picks");
}

}  // namespace

int main() {
    test_fill_order();
    test_swaps();
    test_random_layers();
    test_looks();
    std::printf("mistral5_tp_refill_test: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
