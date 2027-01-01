// tests/core/ram_classes_test.cpp - the size classes of a RAM tier that spills to the file: the least-padding capacities
// against every partition, the places a layer gets, and which place or victim a blob takes.
#include "basalt/core/ram_classes.hpp"
#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

using namespace basalt::core::policy;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

using Sizes = std::vector<std::pair<uint64_t, uint64_t>>;
using Bytes = std::vector<uint64_t>;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

/// The padding of `sizes` in the ascending `caps`, each size in the smallest that fits it; UINT64_MAX when one fits none.
uint64_t padding(const Sizes& sizes, const Bytes& caps) {
    uint64_t sum = 0;
    for (const auto& [bytes, count] : sizes) {
        const auto cap = std::lower_bound(caps.begin(), caps.end(), bytes);
        if (cap == caps.end()) return UINT64_MAX;
        sum += (*cap - bytes) * count;
    }
    return sum;
}

/// Every set of at most `most` capacities out of the ascending distinct `sizes`, the largest always in: the least padding,
/// and the fewest capacities that reach it.
std::pair<uint64_t, size_t> brute_force(const Sizes& sizes, size_t most) {
    std::pair<uint64_t, size_t> best{UINT64_MAX, 0};
    for (uint32_t pick = 0; pick < 1u << (sizes.size() - 1); ++pick) {
        Bytes caps;
        for (size_t i = 0; i + 1 < sizes.size(); ++i)
            if (pick >> i & 1u) caps.push_back(sizes[i].first);
        caps.push_back(sizes.back().first);
        if (caps.size() <= most) best = std::min(best, {padding(sizes, caps), caps.size()});
    }
    return best;
}

void check_least_waste() {
    CHECK(least_waste_classes({}, 4).empty());
    CHECK(least_waste_classes({{100, 3}}, 0).empty());
    CHECK((least_waste_classes({{100, 3}}, 4) == Bytes{100}));
    CHECK((least_waste_classes({{100, 3}, {300, 1}, {200, 2}}, 1) == Bytes{300}));
    // up to as many distinct sizes as classes: each its own, nothing padded, whatever the order and the repeats
    CHECK((least_waste_classes({{30, 1}, {10, 2}, {20, 1}, {10, 1}, {40, 5}, {30, 1}}, 4) == Bytes{10, 20, 30, 40}));
    CHECK((least_waste_classes({{20, 1}, {10, 1}, {10, 1}}, 4) == Bytes{10, 20}));
    // the fewest classes among equal padding: a size no blob has needs none of its own, but the largest is always there
    CHECK((least_waste_classes({{10, 5}, {20, 0}, {30, 3}}, 3) == Bytes{10, 30}));
    CHECK((least_waste_classes({{10, 5}, {30, 0}}, 4) == Bytes{10, 30}));
    CHECK((least_waste_classes({{10, 0}, {30, 5}}, 4) == Bytes{30}));
    // the repeats of a size count together: one class goes to the size with many blobs
    CHECK((least_waste_classes({{10, 1}, {20, 1}, {20, 1}, {20, 8}, {30, 1}}, 2) == Bytes{20, 30}));
    // six distinct sizes stay exact under the six spill classes
    CHECK((least_waste_classes({{530, 1}, {640, 1}, {770, 1}, {910, 1}, {1000, 1}, {1100, 1}},
                              kSpillRamClasses) == Bytes{530, 640, 770, 910, 1000, 1100}));

    Lcg rng{2468};
    for (int round = 0; round < 300; ++round) {
        const size_t m = 6 + rng.next() % 3;
        Sizes sizes;
        uint64_t at = 0;
        for (size_t i = 0; i < m; ++i) {
            at += 1 + rng.next() % 1000;
            sizes.push_back({at, rng.next() % 12});   // some with no blob
        }
        Sizes shuffled = sizes;
        for (size_t i = m; i > 1; --i) std::swap(shuffled[i - 1], shuffled[rng.next() % i]);
        for (size_t most = 1; most <= 6; ++most) {
            const Bytes caps = least_waste_classes(shuffled, most);
            const auto [least, fewest] = brute_force(sizes, most);
            CHECK(!caps.empty() && caps.size() <= most && caps.back() == sizes.back().first);
            CHECK(std::is_sorted(caps.begin(), caps.end()) && std::adjacent_find(caps.begin(), caps.end()) == caps.end());
            CHECK(padding(sizes, caps) == least);
            CHECK(caps.size() == fewest);
        }
    }
}

/// A layer of experts `ranked` hottest first, the first `on_card` of them on a card: its places for every count held.
void check_layer(const Bytes& ranked, size_t on_card) {
    Sizes sizes;
    for (const uint64_t b : ranked) sizes.push_back({b, 1});
    const Bytes caps = least_waste_classes(sizes, kSpillRamClasses);
    CHECK(caps.size() >= 2);
    if (caps.size() < 2) return;
    const uint64_t max_blob = caps.back();
    const Bytes off(ranked.begin() + (std::ptrdiff_t) on_card, ranked.end());
    for (const bool spare : {true, false}) {
        uint64_t before = 0;
        for (size_t k = 0; k <= off.size(); ++k) {
            const Bytes held(off.begin(), off.begin() + (std::ptrdiff_t) k);
            const RamClassPlan plan = plan_ram_class_slots(caps, ranked, off, held, spare);
            const uint64_t span = tiered_class_span_bytes(caps, ranked, off, held, spare);
            CHECK(plan.total_bytes == span);
            CHECK(span == tiered_class_span_bytes(caps, ranked, off, Bytes(held.rbegin(), held.rend()), spare));
            CHECK(span <= (uint64_t) (k + (spare ? 1 : 0)) * max_blob);
            if (k == 0) {
                CHECK(span == 0 && plan.slot_caps.empty());
                continue;
            }
            CHECK(span > before);
            before = span;
            CHECK(plan.slot_caps.size() == k + (spare ? 1 : 0));
            if (plan.slot_caps.size() != k + (spare ? 1 : 0)) return;
            uint64_t sum = 0;
            for (const uint64_t cap : plan.slot_caps) {
                CHECK(std::find(caps.begin(), caps.end(), cap) != caps.end());
                sum += cap;
            }
            CHECK(sum == span);
            for (size_t i = 0; i < k; ++i) CHECK(held[i] <= plan.slot_caps[i]);
            if (spare) CHECK(plan.slot_caps.back() == max_blob);
            // the layer has an expert of the widest class: one place for it, and one beside it to move another through
            CHECK(std::count(plan.slot_caps.begin(), plan.slot_caps.end(), max_blob) >= (spare ? 2 : 1));
        }
    }
}

void check_plans() {
    constexpr size_t kExperts = 48;
    const uint64_t size_of[] = {530, 640, 770, 910, 1000, 1100, 700, 850};
    for (const size_t on_card : {(size_t) 0, (size_t) 16, (size_t) 24, kExperts - 1}) {
        Bytes hot, cold, turns;
        for (size_t r = 0; r < kExperts; ++r) {
            hot.push_back(r < kExperts / 3 ? 1000 : r < kExperts / 2 ? 770 : 530);         // the hottest are the largest
            cold.push_back(r < kExperts / 2 ? 530 : r < 2 * kExperts / 3 ? 770 : 1000);    // the coldest are
            turns.push_back(r % 2 ? 1000 : 530);
        }
        check_layer(hot, on_card);
        check_layer(cold, on_card);
        check_layer(turns, on_card);
        Lcg rng{97531 + on_card};
        for (int round = 0; round < 60; ++round) {
            Bytes any{530, 1000};   // two sizes at least
            while (any.size() < kExperts) any.push_back(size_of[rng.next() % (2 + (size_t) round % 7)]);
            for (size_t i = kExperts; i > 1; --i) std::swap(any[i - 1], any[rng.next() % i]);
            check_layer(any, on_card);
        }
    }
    // a slot size above every expert: the spare alone has it
    const RamClassPlan plan = plan_ram_class_slots({500, 900}, {500, 500, 500}, {500, 500}, {500}, true);
    CHECK((plan.slot_caps == Bytes{500, 900}) && plan.total_bytes == 1400);
    // the experts off the cards that need a wide place get their share of them before one is held
    CHECK((compute_ram_class_counts({10, 20}, {10, 10, 20, 20}, {10, 10, 20, 20}, {10, 10}) == std::vector<size_t>{1, 1}));
}

void check_places() {
    const Bytes caps{100, 300, 200, 200, 400};
    const auto cap_of = [&](int32_t p) { return caps[(size_t) p]; };
    const std::vector<int32_t> places{4, 1, 3, 2, 0};
    CHECK(pick_tightest_place(places, 50, cap_of) == 4);
    CHECK(pick_tightest_place(places, 100, cap_of) == 4);
    CHECK(pick_tightest_place(places, 101, cap_of) == 2);   // the first of the two that fit as well
    CHECK(pick_tightest_place(places, 201, cap_of) == 1);
    CHECK(pick_tightest_place(places, 400, cap_of) == 0);
    CHECK(pick_tightest_place(places, 401, cap_of) == places.size());
    CHECK(pick_tightest_place({}, 1, cap_of) == 0);
}

void check_victims() {
    const Bytes caps{300, 100, 200, 100, 200, 300};
    const auto cap_of = [&](int32_t p) { return caps[(size_t) p]; };
    const std::vector<int32_t> idx{0, 1, -1, 2, 3, 4, 5};   // expert 2 is not in RAM
    const int n = (int) idx.size();
    // cold: the tightest place that fits, then the lowest id
    const Bytes cold(idx.size(), 0);
    CHECK(pick_fitting_victim(idx.data(), cold.data(), n, nullptr, 0, 50, cap_of) == 1);
    CHECK(pick_fitting_victim(idx.data(), cold.data(), n, nullptr, 0, 150, cap_of) == 3);
    CHECK(pick_fitting_victim(idx.data(), cold.data(), n, nullptr, 0, 250, cap_of) == 0);
    CHECK(pick_fitting_victim(idx.data(), cold.data(), n, nullptr, 0, 301, cap_of) == -1);
    // in use: the oldest whose place fits, also where that is wider than the tightest
    const Bytes used{5, 9, 0, 7, 3, 6, 4};
    CHECK(pick_fitting_victim(idx.data(), used.data(), n, nullptr, 0, 50, cap_of) == 4);
    CHECK(pick_fitting_victim(idx.data(), used.data(), n, nullptr, 0, 150, cap_of) == 6);
    const int busy[] = {6, 4, 0};
    CHECK(pick_fitting_victim(idx.data(), used.data(), n, busy, 2, 50, cap_of) == 0);
    CHECK(pick_fitting_victim(idx.data(), used.data(), n, busy, 3, 150, cap_of) == 5);
    CHECK(pick_fitting_victim(idx.data(), used.data(), n, busy, 3, 250, cap_of) == -1);
    // places of one size: the victims of a tier without classes
    Lcg rng{1357};
    for (int round = 0; round < 500; ++round) {
        std::vector<int32_t> at(32);
        Bytes stamp(at.size());
        for (size_t e = 0; e < at.size(); ++e) {
            at[e] = rng.next() % 3 ? (int32_t) e : -1;
            stamp[e] = rng.next() % 8;
        }
        int skip[4];
        for (int& s : skip) s = (int) (rng.next() % at.size());
        const int got = pick_fitting_victim(at.data(), stamp.data(), (int) at.size(), skip, 4, 100, [](int32_t) { return (uint64_t) 100; });
        CHECK(got == pick_victim(at.data(), stamp.data(), (int) at.size(), skip, 4));
    }
}

}  // namespace

int main() {
    check_least_waste();
    check_plans();
    check_places();
    check_victims();
    std::printf("ram_classes_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
