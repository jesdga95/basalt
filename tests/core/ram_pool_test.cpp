// tests/core/ram_pool_test.cpp - the RAM places the layers of a spilling tier share: whose place a miss takes, and the places
// it must leave alone.
#include "basalt/core/ram_pool.hpp"
#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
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

constexpr int kExperts = 64;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

/// `held[l]` experts of layer l, from expert 0 up, each in a place of `cap(l, i)` bytes; layer l is pinned when pinned[l].
struct Tier {
    RamPool pool;
    std::vector<uint64_t> stamp;
    std::vector<uint16_t> looks;
    uint64_t now = 1000;

    template <class CapFn>
    Tier(const std::vector<int>& held, const std::vector<bool>& pinned, CapFn&& cap, int top_k = 1)
        : stamp(held.size() * kExperts, 0), looks(held.size() * kExperts, 0) {
        std::vector<RamPool::Place> places;
        for (size_t l = 0; l < held.size(); ++l)
            for (int i = 0; i < held[l]; ++i) places.push_back({(int32_t) l, i, (uint64_t) cap((int) l, i), (bool) pinned[l]});
        pool.open((int) held.size(), kExperts, places);
        for (size_t p = 0; p < places.size(); ++p) pool.own((int32_t) p, places[p].span, places[p].index);
        pool.set_floors(top_k);
        pool.next_window();
    }
    void used(int layer, int expert, uint64_t at, int count) {
        stamp[(size_t) (layer * kExperts + expert)] = at;
        looks[(size_t) (layer * kExperts + expert)] = (uint16_t) count;
    }
    int32_t victim(int layer, uint64_t need, bool pinned = true) const {
        return pool.victim(layer, need, pinned, stamp.data(), looks.data(), now, /*recent_span=*/8);
    }
    /// The expert whose place a miss of `layer` takes, as layer * kExperts + expert.
    int32_t loser(int layer, uint64_t need, bool pinned = true) const {
        const int32_t p = victim(layer, need, pinned);
        return p < 0 ? -1 : pool.owner(p);
    }
};

constexpr int32_t key(int layer, int expert) { return layer * kExperts + expert; }

// A busy layer takes the places of one whose experts are not used any more.
void check_cross_layer() {
    Tier t({20, 20}, {true, true}, [](int, int) { return 100; });
    for (int e = 0; e < 20; ++e) t.used(0, e, 900 + (uint64_t) e, 5), t.used(1, e, 500 + (uint64_t) e, 1);
    t.used(1, 7, 100, 1);   // as few lookups as its layer's others, and the oldest
    const int32_t p = t.victim(0, 100);
    CHECK(p >= 0 && t.pool.owner(p) == key(1, 7));
    if (p < 0) return;
    CHECK(t.pool.at(p).span == 1 && t.pool.at(p).index == 7);
    t.pool.own(p, 0, 40);
    t.used(0, 40, 999, 1);
    CHECK(t.pool.owner(p) == key(0, 40) && t.pool.at(p).span == 1);   // the memory stays where it was allocated
    CHECK(t.pool.held_by(0) == 21 && t.pool.held_by(1) == 19);
    // fewer lookups go before an older stamp, and a recent use counts for more
    t.used(1, 3, 999, 0);
    CHECK(t.loser(0, 100) == key(1, 0));
    t.now = 2000;
    CHECK(t.loser(0, 100) == key(1, 3));
    // the place can go back the same way
    t.used(0, 40, 50, 0);
    CHECK(t.loser(1, 100) == key(0, 40));
}

// Before anything is used a layer gives up its own places, then those of the layer with the most.
void check_ties() {
    Tier t({20, 20, 30}, {true, true, true}, [](int, int) { return 100; });
    CHECK(t.loser(1, 100) == key(1, 0));
    for (int e = 0; e < 20; ++e) t.used(1, e, 900, 4);
    CHECK(t.loser(1, 100) == key(2, 0));
}

// A blob takes the smallest capacity that fits, a wider one only when that has nothing to give, and never leaves its pin state.
void check_isolation() {
    Tier t({40, 40, 40}, {true, true, false}, [](int, int i) { return i % 2 ? 300 : 200; });
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 40; ++e) t.used(l, e, 500, e % 2 ? 0 : 3);   // the wide places are the colder ones
    for (const uint64_t need : {(uint64_t) 150, (uint64_t) 200}) {
        const int32_t p = t.victim(0, need);
        CHECK(p >= 0 && t.pool.at(p).cap == 200 && t.pool.at(p).pinned);
    }
    int32_t p = t.victim(0, 201);
    CHECK(p >= 0 && t.pool.at(p).cap == 300 && t.pool.at(p).pinned);
    CHECK(t.victim(0, 301) == -1);
    // the unpinned layer's experts were never used, yet no pinned layer takes their places, nor the other way round
    p = t.victim(2, 200, /*pinned=*/false);
    CHECK(p >= 0 && !t.pool.at(p).pinned && t.pool.at(p).span == 2);
    CHECK(t.pool.widest(0, true) == 300 && t.pool.widest(2, false) == 300);
    // every narrow pinned place in use by this window: the next capacity serves
    for (int32_t q = 0; q < 80; q += 2) t.pool.use(q);
    p = t.victim(0, 150);
    CHECK(p >= 0 && t.pool.at(p).cap == 300 && t.pool.at(p).pinned);
    for (int32_t q = 1; q < 80; q += 2) t.pool.use(q);
    CHECK(t.victim(0, 150) == -1 && t.pool.widest(0, true) == 0 && t.pool.widest(2, false) == 300);
    t.pool.next_window();
    p = t.victim(0, 150);
    CHECK(p >= 0 && t.pool.at(p).cap == 200);
}

// Other layers leave a layer its floor. The layer itself can still turn its own places over.
void check_floor() {
    for (const int top_k : {4, 18}) {
        const int floor = std::max(top_k, kPoolFloor);
        Tier t({30, 30, 10}, {true, true, true}, [](int, int) { return 100; }, top_k);
        for (int e = 0; e < 30; ++e) t.used(0, e, 900, 9);
        int taken = 0;
        for (int e = 30; e < kExperts; ++e) {
            const int32_t p = t.victim(0, 100);
            if (p < 0 || t.pool.owner(p) / kExperts != 1) break;
            t.pool.own(p, 0, e);
            t.used(0, e, 900, 9);
            ++taken;
        }
        CHECK(taken == 30 - floor && t.pool.held_by(1) == floor);
        CHECK(t.pool.held_by(2) == 10);   // it started below the floor and gave nothing
        for (int l = 0; l < 3; ++l) {
            const int32_t o = t.loser(l, 100);
            CHECK(o >= 0 && o / kExperts == l);
        }
    }
}

// A place that a copy of another layer still reads is passed over until its last reader is done.
void check_holds() {
    Tier t({20, 20}, {true, true}, [](int, int) { return 100; });
    for (int e = 0; e < 20; ++e) t.used(0, e, 900, 9), t.used(1, e, 500, 3);
    t.used(1, 4, 100, 0);
    const int32_t coldest = t.victim(0, 100);
    CHECK(coldest >= 0 && t.pool.owner(coldest) == key(1, 4));
    t.pool.hold(coldest);
    t.pool.hold(coldest);
    CHECK(t.victim(0, 100) != coldest && t.victim(1, 100) != coldest);
    t.pool.next_window();   // a copy can outlast its window
    CHECK(t.victim(0, 100) != coldest);
    t.pool.release(coldest);
    CHECK(t.victim(0, 100) != coldest);
    t.pool.release(coldest);
    CHECK(t.victim(0, 100) == coldest);
    t.pool.hold(-1);
    t.pool.release(-1);
    t.pool.vacate(coldest);   // a free place holds no expert to evict
    CHECK(t.victim(0, 100) != coldest && t.pool.held_by(1) == 19);
}

// Random windows: no miss takes a place that is held, used by the window, of the other pin state or past a layer's floor, and
// the same stream gives the same places again.
void check_churn() {
    std::vector<int32_t> first;
    for (int pass = 0; pass < 2; ++pass) {
        const std::vector<int> held{24, 40, 17, 30};
        const std::vector<bool> pinned{true, true, false, true};
        const auto need_of = [](int e) { return (uint64_t) (e % 3 == 0 ? 300 : 200); };
        Tier t(held, pinned, [&](int, int i) { return need_of(i); });
        std::vector<int32_t> place(held.size() * kExperts, -1), log;
        for (int l = 0, p = 0; l < 4; ++l)
            for (int i = 0; i < held[(size_t) l]; ++i) place[(size_t) key(l, i)] = p++;
        Lcg rng{97531};
        std::vector<int32_t> reading;
        for (int w = 0; w < 400; ++w) {
            t.pool.next_window();
            std::vector<int32_t> in_window;
            for (int l = 0; l < 4; ++l) {
                int ids[6];
                for (int& e : ids) e = (int) std::min(rng.next() % kExperts, rng.next() % kExperts);
                ++t.now;
                for (const int e : ids)
                    if (const int32_t p = place[(size_t) key(l, e)]; p >= 0) t.pool.use(p), in_window.push_back(p);
                for (const int e : ids) {
                    int32_t& mine = place[(size_t) key(l, e)];
                    if (mine < 0) {
                        const int32_t p = t.victim(l, need_of(e), pinned[(size_t) l]);
                        log.push_back(p);
                        if (p < 0) continue;
                        const int32_t out = t.pool.owner(p);
                        const int from = out / kExperts;
                        CHECK(t.pool.at(p).cap >= need_of(e) && t.pool.at(p).pinned == pinned[(size_t) l]);
                        CHECK(std::find(in_window.begin(), in_window.end(), p) == in_window.end());
                        CHECK(std::find(reading.begin(), reading.end(), p) == reading.end());
                        CHECK(from == l || t.pool.held_by(from) > kPoolFloor);
                        place[(size_t) out] = -1;
                        mine = p;
                        t.pool.own(p, l, e);
                        t.pool.use(p);
                        in_window.push_back(p);
                    }
                    t.stamp[(size_t) key(l, e)] = t.now;
                    count_look(t.looks[(size_t) key(l, e)]);
                }
                if (const int32_t p = place[(size_t) key(l, ids[0])]; p >= 0) t.pool.hold(p), reading.push_back(p);
                if (reading.size() > 9) {
                    t.pool.release(reading.front());
                    reading.erase(reading.begin());
                }
            }
            if (w % 64 == 63)
                for (uint16_t& u : t.looks) u >>= 1;
        }
        int total = 0;
        for (int l = 0; l < 4; ++l) {
            const auto from = place.begin() + l * kExperts;
            CHECK(t.pool.held_by(l) == (int) std::count_if(from, from + kExperts, [](int32_t p) { return p >= 0; }));
            total += t.pool.held_by(l);
        }
        CHECK(total == 24 + 40 + 17 + 30 && t.pool.held_by(2) == 17);
        if (pass == 0) first = log;
        else CHECK(log == first);
    }
}

}  // namespace

int main() {
    check_cross_layer();
    check_ties();
    check_isolation();
    check_floor();
    check_holds();
    check_churn();
    CHECK(!RamPool().on());
    std::printf("ram_pool_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
