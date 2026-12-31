// tests/core/tier_policy_test.cpp - the tier admission and placement rules on synthetic id streams.
#include "basalt/core/ram_classes.hpp"
#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <utility>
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

static void check_ram_victims() {
    const Homes spill{30, 0, 55, 299};
    CHECK(look_half_life(0, spill, false) == kUseHalfLife);
    CHECK(look_half_life(0, spill, true) == 0);
    CHECK(look_half_life(256, spill, false) == 256);
    CHECK(look_half_life(256, spill, true) == 256);
    CHECK(look_half_life(0, {30, 0, 354, 0}, false) == 0);
    CHECK(look_half_life(0, {30, 0, 0, 354}, false) == 0);

    const int layers = 3;
    const uint64_t now = 100, span = recent_look_span(layers);
    CHECK(span == 8ull * layers);
    const int32_t idx[] = {2, 0, -1, 1};
    const uint64_t caps[] = {200, 100, 300};
    const auto cap = [&](int32_t p) { return caps[p]; };
    uint64_t stamp[] = {now - span - 2, now - span - 1, 0, 0};
    uint16_t looks[] = {5, 1, 0, 0};
    const int ids[] = {3, 1, 0};
    const auto uniform = [&](int busy) {
        return pick_victim_by_use(idx, stamp, looks, 4, ids, busy, now, span);
    };
    const auto fitting = [&](int busy, uint64_t need) {
        return pick_fitting_victim_by_use(idx, stamp, looks, 4, ids, busy, now, span, need, cap);
    };
    // Outside the boost, a more recent one-off gives way before a steady expert.
    CHECK(pick_victim(idx, stamp, 4, ids, 1) == 0);
    CHECK(pick_fitting_victim(idx, stamp, 4, ids, 1, 200, cap) == 0);
    CHECK(uniform(1) == 1 && fitting(1, 200) == 1);
    CHECK(uniform(2) == 0 && fitting(2, 200) == 0);
    CHECK(uniform(3) == -1 && fitting(3, 200) == -1);
    CHECK(fitting(0, 201) == 0 && fitting(0, 301) == -1);

    // On the next token the new expert ties three stale looks, but still yields to four.
    stamp[1] = now - layers;
    looks[0] = 3;
    CHECK(uniform(1) == 0 && fitting(1, 200) == 0);
    looks[0] = 4;
    CHECK(uniform(1) == 1 && fitting(1, 200) == 1);
    looks[0] = 2;
    stamp[1] = now - span;
    CHECK(uniform(1) == 0 && fitting(1, 200) == 0);
    --stamp[1];
    CHECK(uniform(1) == 1 && fitting(1, 200) == 1);

    // Age beats capacity. Only on an exact tie does the smaller fitting place win.
    looks[0] = looks[1];
    CHECK(uniform(1) == 0 && fitting(1, 200) == 0);
    std::swap(stamp[0], stamp[1]);
    CHECK(uniform(1) == 1 && fitting(1, 200) == 1);
    stamp[0] = stamp[1];
    CHECK(uniform(1) == 0 && fitting(1, 200) == 1);
    CHECK(fitting(0, 200) == 1);   // the untouched place is too small
    CHECK(fitting(0, 100) == 3);
    CHECK(pick_victim_by_use(idx, stamp, looks, 4, nullptr, 0, now, span) == 3);
    CHECK(pick_fitting_victim_by_use(idx, stamp, looks, 4, ids, 1, now, span, 200,
                                     [](int32_t) { return 200ull; }) == 0);

    // A returning home must skip even the best candidate if its place is still in flight.
    const auto idle = [](int e) { return e != 1; };
    CHECK(pick_fitting_victim_by_use(idx, stamp, looks, 4, now, span, 200, cap, idle) == 0);
    const uint64_t visited[] = {1, 2, 0, 0};
    for (uint64_t need : {100, 200, 300, 400}) {
        const int wanted = pick_fitting_victim(idx, visited, 4, ids, 1, need, cap);
        CHECK(pick_fitting_victim_by_use(idx, visited, nullptr, 4, now, span, need, cap,
                                         [](int e) { return e != 3; }) == wanted);
    }
}

// One layer with fixed VRAM homes. Both caches see the same distinct picks, including hits on the card.
static void check_spill_misses() {
    constexpr int n = 384, vram = 30, ram = 55, k = 6;
    int32_t lru[n], by_use[n];
    uint64_t stamp[n] = {};
    uint16_t looks[n] = {};
    uint32_t zipf[n], total = 0;
    for (int e = 0; e < n; ++e) {
        lru[e] = by_use[e] = e >= vram && e < vram + ram ? e - vram : -1;
        total += (1u << 20) / (uint32_t) (e + 1);
        zipf[e] = total;
    }
    uint64_t seed = 12345;
    const auto next = [&] {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (seed >> 33);
    };
    const auto tail = [&] { return vram + ram + (int) (next() % (n - vram - ram)); };
    int burst = 0, lru_misses = 0, use_misses = 0;
    for (uint64_t t = 0; t < 8192; ++t) {
        if (use_half_life(t, 1))
            for (uint16_t& x : looks) x >>= 1;
        // A short burst from a randomly chosen tail expert each cycle, plus one noisy pick every token.
        if (t % 32 == 0) burst = tail();
        int ids[k], count = 0;
        if (t % 32 < 4) ids[count++] = burst;
        while (count < k) {
            const int e = count == k - 1 ? tail() : (int) (std::upper_bound(zipf, zipf + n, next() % total) - zipf);
            if (std::find(ids, ids + count, e) == ids + count) ids[count++] = e;
        }
        // As in lookup, reserve every destination before stamping the window.
        for (int e : ids) {
            if (e < vram) continue;
            if (lru[e] < 0) {
                const int v = pick_victim(lru, stamp, n, ids, k);
                CHECK(v >= 0);
                if (v < 0) return;
                std::swap(lru[e], lru[v]);
                ++lru_misses;
            }
            if (by_use[e] < 0) {
                const int v = pick_victim_by_use(by_use, stamp, looks, n, ids, k, t + 1, recent_look_span(1));
                CHECK(v >= 0);
                if (v < 0) return;
                std::swap(by_use[e], by_use[v]);
                ++use_misses;
            }
        }
        for (int e : ids) {
            stamp[e] = t + 1;
            count_look(looks[e]);
        }
    }
    CHECK(use_misses < lru_misses);
}

static void check_place_slack() {
    CHECK(place_slack({30, 0, 55, 299}) == kPlaceSlack);
    CHECK(place_slack({30, 0, 354, 0}) == 0 && place_slack({0, 0, 384, 0}) == 0);

    // Whatever the pack's offsets and the experts' size, an expert starts in its place at its page offset in the file.
    for (const uint64_t blob : std::vector<uint64_t>{1, 144, 4096, 110592, 161280, 3342336, (14ull << 20) + 3584})
        for (const uint64_t lead : std::vector<uint64_t>{0, 7, 784, 4095, (2ull << 20) + 64})
            for (uint64_t place = 0; place < 5; ++place)
                for (uint64_t e = 0; e < 17; ++e) {
                    const uint64_t at = place * (blob + kPlaceSlack), off = lead + e * blob, shift = place_shift(off, at);
                    CHECK(shift < kPlaceSlack);   // so the expert ends before the next place
                    CHECK((at + shift) % kPlaceSlack == off % kPlaceSlack);
                }

    // Places that take every expert off the cards have no slack. One expert more, and all of them do.
    static constexpr uint64_t one = 100000;
    const auto fit = [](uint64_t room) { return [room](uint64_t slack) { return (int) (room / (one + slack)); }; };
    CHECK(ram_slots_with_slack(20, fit(20 * one)) == 20);
    CHECK(ram_slots_with_slack(21, fit(20 * one)) == 19);
    CHECK(ram_slots_with_slack(21, fit(20 * (one + kPlaceSlack))) == 20);
    CHECK(ram_slots_with_slack(21, fit(0)) == 0 && ram_slots_with_slack(0, fit(0)) == 0);
}

int main() {
    check_ram_victims();
    check_place_slack();
    check_spill_misses();

    // admission window: only a repeat inside the window counts, the first miss never does
    CHECK(!repeat_miss(0, 100, kPromoteWindow));
    CHECK(repeat_miss(10 + 1, 10 + kPromoteWindow, kPromoteWindow));
    CHECK(!repeat_miss(10 + 1, 10 + kPromoteWindow + 1, kPromoteWindow));

    // ghost reset: a stream where one expert misses every 40 tokens is admitted on its second miss, one every 100 never
    for (int period : {40, 100}) {
        uint64_t last = 0;
        int admitted = 0;
        for (uint64_t t = 1; t < 1000; t += (uint64_t) period) {
            if (repeat_miss(last, t, kPromoteWindow)) ++admitted;
            last = t + 1;
        }
        CHECK(period == 40 ? admitted > 0 : admitted == 0);
    }

    // CPU-first split: the CPU keeps half (rounded up), the file-backed misses stay with it
    for (int p = 0; p <= 16; ++p) CHECK(bus_count(p, 0) == p / 2);
    CHECK(bus_count(2, 1) == 1);
    CHECK(bus_count(1, 2) == 1);
    CHECK(bus_count(3, 3) == 3);
    for (int p = 0; p <= 6; ++p)
        for (int f = 0; f <= 6 - p; ++f) {
            const int b = bus_count(p, f);
            CHECK(b >= 0 && b <= p);
            CHECK(p + f - b >= f);   // the CPU always takes every file-backed miss
        }

    // the second card's link: half the bus's misses, rounded down, whenever the bus takes at least two misses
    for (int p = 0; p <= 16; ++p) CHECK(peer_bus_count(p, 0) == p / 4);
    CHECK(peer_bus_count(3, 1) == 1);   // the file-backed miss and a pinned one on the CPU, two pinned on the bus
    CHECK(peer_bus_count(1, 3) == 0);
    for (int b = 0; b <= 24; ++b) {
        const int n = adaptive_peer_bus_count(b);
        CHECK(n >= 0 && n <= b - n);
    }
    // asymmetric PCIe links: fast main (8:1 link ratio) + slow peer keeps misses on main; 2:1 gives 1/3 to peer;
    // faster peer (1:4) shifts proportionally more misses to the peer without starving main
    CHECK(adaptive_peer_bus_count(4, 63.0, 7.8) == 0);
    CHECK(adaptive_peer_bus_count(6, 31.5, 15.75) == 2);
    CHECK(adaptive_peer_bus_count(5, 15.75, 63.0) == 4);
    CHECK(adaptive_peer_bus_count(2, 15.75, 63.0) == 1);
    for (int p = 0; p <= 16; ++p)
        for (int f = 0; f <= 16 - p; ++f) {
            const int n = peer_bus_count(p, f);
            CHECK(n >= 0 && n <= bus_count(p, f) - n);   // the main card's link keeps at least as many
        }

    // adaptive bus/CPU split: at the even share it is exactly bus_count, and the share only walks the split, never
    // dropping a bus fetch as it grows, keeping every file-backed miss with the CPU and never fetching more than pinned
    for (int p = 0; p <= 24; ++p)
        for (int f = 0; f <= 12; ++f) {
            CHECK(adaptive_bus_count(p, f, kBusShareInit) == bus_count(p, f));
            CHECK(adaptive_bus_count(p, f, 0.0f) == adaptive_bus_count(p, f, kBusShareMin));   // shares below clamp to the floor
            CHECK(adaptive_bus_count(p, f, 1.0f) == adaptive_bus_count(p, f, kBusShareMax));   // ... and above to the ceiling
            int prev = -1;
            for (int i = 0; i <= 100; ++i) {   // monotone and within bounds across every share
                const int b = adaptive_bus_count(p, f, 0.01f * (float) i);
                CHECK(b >= 0 && b <= p);
                CHECK(p + f - b >= f);   // the CPU always takes every file-backed miss
                CHECK(b >= prev);
                prev = b;
            }
        }
    CHECK(adaptive_bus_count(0, 5, kBusShareMax) == 0);   // no pinned miss: no bus fetch
    CHECK(adaptive_bus_count(1, 0, kBusShareMin) == 0);   // single miss stays on the CPU (matches bus_count)
    CHECK(adaptive_bus_count(6, 0, kBusShareMin) == 1);   // small-K T=1 window (e.g. deepseek41 K=6) still probes the bus at the floor
    CHECK(adaptive_bus_count(2, 0, kBusShareMin) == 1);
    CHECK(adaptive_bus_count(10, 0, kBusShareMin) >= 1);  // the floor share still keeps a pinned miss on the bus

    // one fetch observation nudges one step toward the idle side and the share never leaves the band
    CHECK(update_bus_share(kBusShareInit, true) == kBusShareInit - kBusShareStep);
    CHECK(update_bus_share(kBusShareInit, false) == kBusShareInit + kBusShareStep);
    CHECK(update_bus_share(kBusShareMin, true) == kBusShareMin);
    CHECK(update_bus_share(kBusShareMax, false) == kBusShareMax);
    {
        float down = kBusShareInit;
        for (int i = 0; i < 1000; ++i) down = update_bus_share(down, true);
        CHECK(down == kBusShareMin);
        float up = kBusShareInit;
        for (int i = 0; i < 1000; ++i) up = update_bus_share(up, false);
        CHECK(up == kBusShareMax);
        for (int i = 1; i < 120; ++i) {   // every share with a whole step free on both sides moves exactly one, down when busy, up when idle
            const float s = kBusShareMin + kBusShareStep * (float) i;
            if (s - kBusShareStep < kBusShareMin || s + kBusShareStep > kBusShareMax) continue;
            CHECK(update_bus_share(s, true) == s - kBusShareStep);
            CHECK(update_bus_share(s, false) == s + kBusShareStep);
        }
    }

    // the adaptive controller rounds to the nearest miss above the even split, ramps fast for its first observations,
    // and keeps the floor at or below the even split
    CHECK(adaptive_bus_count(1, 0, 0.50f) == 0);
    CHECK(adaptive_bus_count(1, 0, 0.60f) == 1);   // a single pinned miss goes over the bus once PCIe proved faster
    CHECK(adaptive_bus_count(6, 0, 0.95f) == 6);   // fast PCIe + slow CPU: every miss on the bus
    CHECK(adaptive_bus_count(4, 0, 0.95f) == 4);
    CHECK(adaptive_bus_count(6, 0, 0.60f) == 4);   // nearest, not floor (3.6 rounds to 4)
    CHECK(adaptive_bus_count(6, 0, 0.55f) == 3);   // at the even split the floor stays
    CHECK(adaptive_bus_count(1, 3, 0.95f) == 1);   // the bus never takes more than pinned
    CHECK(update_bus_share(kBusShareInit, false, 0) == kBusShareInit + kBusShareFastStep);
    CHECK(update_bus_share(kBusShareInit, true, kBusShareFastObs - 1) == kBusShareInit - kBusShareFastStep);
    CHECK(update_bus_share(kBusShareInit, false, kBusShareFastObs) == kBusShareInit + kBusShareStep);
    CHECK(update_bus_share(kBusShareMin, true, 0) == kBusShareMin);
    CHECK(update_bus_share(kBusShareMax, false, 0) == kBusShareMax);
    {
        float up = kBusShareInit;
        for (uint32_t i = 0; i < kBusShareFastObs; ++i) up = update_bus_share(up, false, i);
        CHECK(up == kBusShareMax);   // the fast ramp reaches the ceiling in kBusShareFastObs observations
        float down = kBusShareInit;
        for (uint32_t i = 0; i < kBusShareFastObs; ++i) down = update_bus_share(down, true, i);
        CHECK(down == kBusShareMin);
    }

    // The warm pool only prices the cold reads. Admission-limited and unpaired splits do not train the share.
    CHECK(cold_bus_split(1, 1, 0.4f, false).copies == 0);
    CHECK(cold_bus_split(1, 1, 0.4f, true).copies == 1);
    CHECK(cold_bus_split(1, 1, 0.4f, true).observe);
    CHECK(!cold_bus_split(1, 5, 0.4f, true).observe);
    CHECK(cold_bus_split(1, 5, 0.4f, true).copies == 1);
    CHECK(cold_bus_split(3, 0, kBusShareMax, true).copies == 2);
    for (int p = 0; p <= 16; ++p)
        for (int f = 0; f <= 16; ++f)
            for (float share : {kBusShareMin, kBusShareInit, kBusShareMax})
                for (bool probe : {false, true}) {
                    const auto split = cold_bus_split(p, f, share, probe);
                    CHECK(split.copies >= 0 && split.copies <= p);
                    CHECK(!split.observe || (probe && split.copies > 0 && split.copies < p + f));
                }

    // the decode-window regimes: the small windows of at most kBusSmallMaxTokens, and the longer ones
    CHECK(bus_regime(1) == 0);
    CHECK(bus_regime(kBusSmallMaxTokens) == 0);
    CHECK(bus_regime(kBusSmallMaxTokens + 1) == 1);
    CHECK(bus_regime(8) == 1);

    // slots by layer weight: the uniform total, within the bounds, deterministic; no weights or equal ones: uniform
    {
        CHECK(layer_slots(141, {}, 16, 512).empty());
        CHECK(layer_slots(10, {1, 1, 1, 1}, 0, 512) == std::vector<int64_t>({10, 10, 10, 10}));
        CHECK(layer_slots(10, {3, 1}, 0, 512) == std::vector<int64_t>({15, 5}));
        CHECK(layer_slots(10, {1, 1, 1}, 0, 512) == std::vector<int64_t>({10, 10, 10}));
        CHECK(layer_slots(1, {1, 1, 1}, 0, 512) == std::vector<int64_t>({1, 1, 1}));
        CHECK(layer_slots(2, {1, 1, 1, 0}, 0, 512) == std::vector<int64_t>({3, 3, 2, 0}));   // the leftover to the lowest layer first
        CHECK(layer_slots(10, {9, 1}, 4, 512) == std::vector<int64_t>({16, 4}));              // the floor holds
        CHECK(layer_slots(10, {9, 1}, 0, 12) == std::vector<int64_t>({12, 8}));               // the ceiling holds
        CHECK(layer_slots(10, {1, 1}, 0, 6) == std::vector<int64_t>({6, 6}));                 // bounds below the total: all they allow
        CHECK(layer_slots(0, {2, 1}, 0, 512) == std::vector<int64_t>({0, 0}));
        const std::vector<float> w = {1.76f, 1.84f, 0.45f, 0.62f, 1.13f};
        for (int64_t pl : {16, 64, 135, 141, 300}) {
            const std::vector<int64_t> n = layer_slots(pl, w, std::min<int64_t>(pl, 16), 512);
            int64_t sum = 0;
            for (int64_t x : n) {
                CHECK(x >= std::min<int64_t>(pl, 16) && x <= 512);
                sum += x;
            }
            CHECK(sum == pl * 5);
            CHECK(n == layer_slots(pl, w, std::min<int64_t>(pl, 16), 512));
        }
    }

    // promotion budget: copies come in pieces of at most kPieceBytes
    CHECK(pieces(7'300'000) == 7);
    CHECK(pieces(kPieceBytes) == 1);
    CHECK(pieces(kPieceBytes + 1) == 2);

    // victim choice: least recently used pinned expert, ties to the lowest id, unpinned and busy ones skipped
    int32_t idx[6] = {0, -1, 2, 3, -1, 5};
    uint64_t st[6] = {50, 1, 20, 20, 0, 90};
    CHECK(pick_victim(idx, st, 6, nullptr, 0) == 2);
    int busy[1] = {2};
    CHECK(pick_victim(idx, st, 6, busy, 1) == 3);
    int32_t none[3] = {-1, -1, -1};
    CHECK(pick_victim(none, st, 3, nullptr, 0) == -1);

    // swap-slot accounting on a model of one layer: a spare slot, a victim and a candidate per swap; the slot set
    // stays a permutation and exactly one expert changes sides each time
    const int n = 8, cover = 5;
    std::vector<int32_t> ri(n, -1);
    for (int e = 0; e < cover; ++e) ri[(size_t) e] = e;
    int spare = cover;
    std::vector<uint64_t> stamp(n, 0);
    for (int step = 0; step < 50; ++step) {
        const int cand = cover + step % (n - cover);   // cycles through file-backed ids
        if (ri[(size_t) cand] >= 0) continue;
        const int v = pick_victim(ri.data(), stamp.data(), n, nullptr, 0);
        CHECK(v >= 0);
        const int32_t vs = ri[(size_t) v];
        ri[(size_t) cand] = spare;
        ri[(size_t) v] = -1;
        spare = vs;
        stamp[(size_t) cand] = (uint64_t) step + 1;
        std::vector<int> seen(cover + 1, 0);
        int pinned = 0;
        for (int e = 0; e < n; ++e)
            if (ri[(size_t) e] >= 0) {
                ++seen[(size_t) ri[(size_t) e]];
                ++pinned;
            }
        ++seen[(size_t) spare];
        CHECK(pinned == cover);
        for (int s : seen) CHECK(s == 1);
    }

    // a KV floor held before the tier opens counts free only against the caches' room of an arrangement: at most one
    // conversation, never the kernel modules' room, never room that holds prompt workspaces alone
    {
        constexpr uint64_t modules = 500, caches = 4000, copies = caches + modules, workspace = 1000, one = 100, vram = 200;
        CHECK(kv_floor_credit(2000, 3000, caches, copies, modules) == 2000);
        CHECK(kv_floor_credit(10000, 3000, caches, copies, modules) == 3000);
        CHECK(kv_floor_credit(10000, 10000, caches, copies, modules) == caches);
        CHECK(kv_floor_credit(10000, 10000, 9000, copies, modules) == caches);   // the modules' room never counts
        CHECK(kv_floor_credit(2000, 3000, 0, workspace + modules, modules) == 0);  // workspaces alone count nothing
        CHECK(kv_floor_credit(0, 3000, caches, copies, modules) == 0);
        // a floor that fits the caches' room leaves the copies as without it, and the slots beside them leave the short
        // prompt's workspaces free whatever the floor
        for (const uint64_t floor : {(uint64_t) 0, (uint64_t) 2000, (uint64_t) 3000}) {
            const uint64_t free0 = 20000, free_b = free0 - floor;
            const int64_t base = slots_beside(free_b + kv_floor_credit(floor, 3000, caches, copies, modules), copies + vram, one, 384);
            CHECK(base == slots_beside(free0, copies + vram, one, 384));
            const uint64_t left = free_b - (uint64_t) base * one;
            const int64_t ext = grow_slots(left, workspace + modules, vram, one, base, 384, -1);
            CHECK(left - (uint64_t) ext * one >= workspace + modules + vram);
        }
    }

    // the slot cap and the reserve hold when the tier grows and when it opens again
    {
        constexpr uint64_t one = 100, room = 1000;
        CHECK(slots_beside(500, 600, one, 8) == 0);
        CHECK(slots_beside(1000, 600, one, 2) == 2);
        CHECK(grow_slots(3000, room, 0, one, 4, 384, -1) == 20);
        CHECK(grow_slots(3000, room, 500, one, 4, 384, -1) == 15);
        CHECK(grow_slots(3000, room, 0, one, 4, 384, 10) == 6);
        CHECK(grow_slots(3000, room, 0, one, 10, 384, 10) == 0);
        CHECK(grow_slots(3000, room, 0, one, 12, 384, 10) == 0);
        CHECK(grow_slots(100000, room, 0, one, 4, 16, -1) == 12);
        CHECK(reclaim_slots(3000, room, 0, one, 8) == 8);
        CHECK(reclaim_slots(3000, room, 2300, one, 8) == 0);
        CHECK(reclaim_slots(3000, room, 2200, one, 8) == 8);
        CHECK(reclaim_slots(3000, room, 1500, one, 30) == 5);
        CHECK(reclaim_slots(3000, room, 2500, one, 30) == 0);
        // the plan's size is fixed: what grow plans at the start is what a prompt's shrink and grow open again, and an
        // exact count the card cannot hold (base + ext below it) is refused while one it holds, or auto, is not
        const int64_t ext = grow_slots(3000, room, 0, one, 4, 384, 10);   // capped at 10 per layer: 6 beside 4
        CHECK(holds_exact(10, 4, ext));
        CHECK(holds_exact(0, 4, 0));
        CHECK(holds_exact(-1, 0, 0));
        CHECK(!holds_exact(12, 4, grow_slots(1000, room, 0, one, 4, 384, 12)));   // room for none: 4 of the 12
        CHECK(holds_exact(12, 4, grow_slots(3000, room, 0, one, 4, 384, 12)));    // room for 8: all 12
        CHECK(holds_exact(5, 8, 0));                                              // base alone above the count
    }

    // homes beside a prompt's staging of each expert they leave off the card: one reading sizes both, the most homes
    // that fit with it; with no staging it is slots_beside
    {
        constexpr uint64_t one = 3000, per_off = 200, keep = 5000;
        constexpr int64_t n = 128;
        CHECK(!staging_possible(n * per_off - 1, one, per_off, n));
        CHECK(staging_possible(n * per_off, one, per_off, n));
        CHECK(staging_possible(n * per_off, per_off, one, n));
        CHECK(staging_possible(0, one, 0, n));
        // With no room even for staging, the decode budget still holds ten homes per layer.
        const auto h_decode = homes_beside(2199, 1200, 92, 0, 512);
        CHECK(!staging_possible(2199, 92, 6, 512) && h_decode == 10);
        CHECK(plan_homes(512, (int) h_decode, 0, 66, -1).file == 436);
        CHECK(plan_homes(512, (int) h_decode, 0, 512, -1).main == 0);
        CHECK(homes_beside(100000, keep, one, 0, n) == slots_beside(100000, keep, one, n));
        CHECK(homes_beside(1000000, keep, one, one, n) == 0);
        CHECK(homes_beside(1000000, keep, one, per_off, 0) == 0);
        for (uint64_t free_b = 0; free_b < keep + (uint64_t) n * one + 10000; free_b += 37) {
            const uint64_t h = (uint64_t) homes_beside(free_b, keep, one, per_off, n);
            CHECK(h <= (uint64_t) n);
            if (h > 0) CHECK(h * one + ((uint64_t) n - h) * per_off + keep <= free_b);
            if (h < (uint64_t) n) CHECK((h + 1) * one + ((uint64_t) n - h - 1) * per_off + keep > free_b);
        }
        // #2120: the plan reads 64 more free than the tier. With the plan's staging as a fixed reserve the tier places a
        // home fewer than that staging assumes; sized from the tier's reading, the staging holds what its homes leave off
        const uint64_t plan_free = keep + (uint64_t) n * per_off + 50 * (one - per_off) + 10, tier_free = plan_free - 64;
        const int64_t h_plan = homes_beside(plan_free, keep, one, per_off, n);
        CHECK(h_plan == 50);
        CHECK(slots_beside(tier_free, keep + (uint64_t) (n - h_plan) * per_off, one, n) == h_plan - 1);
        const int64_t h = homes_beside(tier_free, keep, one, per_off, n);
        CHECK(h == 49 && tier_free - (uint64_t) h * one - keep >= (uint64_t) (n - h) * per_off);
        // On unified memory a carve moves homes to RAM and each adds its staging. Counted in the homes' bytes, the carve
        // takes enough homes for the RAM slots; with the start's staging as a fixed reserve it takes one too few
        const uint64_t ram_one = 1000, gpu_res = 5000, ram_res = 1000;
        const int start = 50, want = 2, min_main = 6;
        auto commit = [&](int k) { return (uint64_t) k * one + (uint64_t) (n - k) * per_off; };
        const uint64_t need = unified_ram_need_avail(ram_res, ram_one, want);
        const uint64_t host = commit(start) + gpu_res + need - 2950;   // short by less than a home, more than its net
        const int old_carve = unified_carve_homes(host, start, one, ram_one, gpu_res + (uint64_t) (n - start) * per_off,
                                                  ram_res, want, min_main);
        CHECK(old_carve == 1 && unified_ram_available_bytes(host, commit(start - old_carve), gpu_res) < need);
        const int c = unified_carve_homes_by_bytes(host, start, commit, ram_one, gpu_res, ram_res, want, min_main);
        CHECK(c == 2 && unified_ram_available_bytes(host, commit(start - c), gpu_res) >= need);
        CHECK(unified_ram_available_bytes(host, commit(start - c + 1), gpu_res) < need);
    }

    // the admission threshold is a parameter: k uses admit, and the count starts over
    for (int k : {1, 2, 3}) {
        uint16_t uses = 0;
        for (int round = 0; round < 3; ++round) {
            for (int i = 1; i < k; ++i) CHECK(!count_use(uses, k));
            CHECK(count_use(uses, k));
            CHECK(uses == 0);
        }
    }

    // promotion by CPU uses: the kPromoteUses-th use earns it and the count starts over; the counts halve once per
    // kUseHalfLife tokens, however the tokens come in windows
    {
        uint16_t uses = 0;
        for (int i = 1; i < kPromoteUses; ++i) CHECK(!count_use(uses));
        CHECK(count_use(uses));
        CHECK(uses == 0);
        CHECK(!count_use(uses));
        int halvings = 0;
        for (uint64_t t = 0; t < 10 * kUseHalfLife; t += 3) halvings += use_half_life(t, 3);
        CHECK(halvings == 10);
        CHECK(!use_half_life(0, kUseHalfLife - 1));
        CHECK(use_half_life(kUseHalfLife - 1, 1));
    }

    // victims by use: the counts saturate and halve once per period however the tokens come in windows; fewer lookups give
    // way first, the one used longest ago among equals
    {
        uint16_t looks = 0;
        for (int i = 0; i < 3 * kLookCap; ++i) count_look(looks);
        CHECK(looks == kLookCap);
        CHECK(look_score(0, 0, 5, 8) == 0);
        CHECK(look_score(4, 9, 10, 0) == 4);
        CHECK(look_score(4, 1, 10, 8) == 4);
        CHECK(look_score(4, 2, 10, 8) == 6);
        CHECK(look_score(kLookCap, 9, 10, 8) == kLookCap + 2);
        std::vector<uint8_t> hits;
        const auto mark = [&](const std::vector<int>& rows, uint64_t now) {
            hits.resize(rows.size());
            return mark_prompt_hits(rows, 2, now, hits.data());
        };
        CHECK(mark({2, 0, 1, 3}, 17) == 20);
        CHECK(hits == std::vector<uint8_t>({1, 0, 1, 1}));
        CHECK(mark({0, 1, 0, 1}, 20) == 21);
        CHECK(hits == std::vector<uint8_t>({0, 1, 0, 1}));
        CHECK(mark({0, 0, 0, 0}, 22) == 22);
        CHECK(hits == std::vector<uint8_t>({0, 0, 0, 0}));
        int halvings = 0;
        for (uint64_t t = 0; t < 10 * 256; t += 3) halvings += crosses(t, 3, 256);
        CHECK(halvings == 10);
        CHECK(!crosses(5, 1000, 0));
        CHECK(yields_before(1, 100, 2, 50));   // fewer lookups first, however recent
        CHECK(yields_before(3, 40, 3, 50));    // the older among equals
        CHECK(!yields_before(3, 50, 3, 50));
        // 4 slots; expert 0 comes every 6th token and every other token brings a new expert: oldest-first always evicts expert 0
        // before it returns, by use it keeps the slot its second visit takes
        for (bool by_use : {false, true}) {
            std::vector<int> slot(4, -1);
            std::vector<uint64_t> stamp(400, 0);
            std::vector<uint16_t> lk(400, 0);
            int hits0 = 0, visits0 = 0, next = 1;
            for (uint64_t t = 1; t <= 300; ++t) {
                if (crosses(t - 1, 1, 64))
                    for (uint16_t& x : lk) x >>= 1;
                const int e = t % 6 == 0 ? 0 : next++;
                visits0 += e == 0;
                stamp[(size_t) e] = t;
                count_look(lk[(size_t) e]);
                if (std::find(slot.begin(), slot.end(), e) != slot.end()) {
                    hits0 += e == 0;
                    continue;
                }
                int v = -1;
                for (int s = 0; s < 4 && (v < 0 || slot[(size_t) v] >= 0); ++s) {
                    const int a = slot[(size_t) s];
                    if (v < 0 || a < 0) {
                        v = s;
                        continue;
                    }
                    const int b = slot[(size_t) v];
                    if (by_use ? yields_before(lk[(size_t) a], stamp[(size_t) a], lk[(size_t) b], stamp[(size_t) b])
                               : stamp[(size_t) a] < stamp[(size_t) b])
                        v = s;
                }
                slot[(size_t) v] = e;
            }
            CHECK(visits0 == 50);
            CHECK(by_use ? hits0 == visits0 - 2 : hits0 == 0);
        }
    }

    {
        using basalt::platform::FileCache;
        for (const bool several_cards : {false, true}) {
            CHECK(refill_cache(true, several_cards, 27, 27) == FileCache::Use);
            for (const bool ram_given : {false, true})   // a cache too small for them all is read around
                CHECK(refill_cache(ram_given, several_cards, 27, 26) == FileCache::Bypass);
        }
        CHECK(refill_cache(false, true, 27, 27) == FileCache::Bypass);
        CHECK(refill_cache(false, false, 27, 27) == FileCache::BypassOnLinux);
    }

    // split_ram_share: a split card's tier owns only a slice of the model's layers and shares the machine's expert RAM
    // room proportionally so ram_cap stays invariant with the whole-model tier instead of doubling on every card.
    {
        const uint64_t GiB = 1ull << 30;
        const uint64_t whole = 206 * GiB;
        // single-card / unset total_layers returns whole_room unchanged
        CHECK(split_ram_share(whole, 40, 0) == whole);
        CHECK(split_ram_share(whole, 40, 40) == whole);
        CHECK(split_ram_share(whole, 40, 20) == whole);
        CHECK(split_ram_share(whole, 0, 40) == whole);
        // exact integer proportionality without overflow on large totals
        CHECK(split_ram_share(whole, 20, 40) == whole / 2);
        CHECK(split_ram_share(whole, 25, 40) + split_ram_share(whole, 15, 40) == whole);
        CHECK(split_ram_share((1ull << 62) + 37, 1, 2) == (1ull << 61) + 18);

        // invariance on uniform layers: 40-layer single-card, 20+20 split, and 25+15 split compute identical ram_cap
        const uint64_t layer_blob = 12 * (1ull << 20);
        auto cap_of = [&](int n_layers, int total_layers) {
            const uint64_t one_each = (uint64_t) n_layers * layer_blob;
            const uint64_t places = split_ram_share(whole, n_layers, total_layers) / one_each;
            return (int) (places > 0 ? places - 1 : 0);
        };
        const int cap_single = cap_of(40, 0);
        CHECK(cap_of(20, 40) == cap_single);
        CHECK(cap_of(25, 40) == cap_single);
        CHECK(cap_of(15, 40) == cap_single);

        // 2x 96 GB + ~256 GB host RAM (whole_room ~206 GiB) on a 40-layer 384-expert UD-Q2_K_XL (81.8 + 96.2 GiB):
        // each split card keeps its VRAM homes (377 / 324) and pins only the remainder (7 / 60) in RAM instead of
        // falsely claiming the whole host RAM and pinning all 384/384 experts on both cards.
        const uint64_t one_c0 = (81800ull << 20) / 384;
        const uint64_t one_c1 = (96200ull << 20) / 384;
        const int cap_c0 = (int) (split_ram_share(whole, 20, 40) / one_c0 - 1);
        const int cap_c1 = (int) (split_ram_share(whole, 20, 40) / one_c1 - 1);
        const Homes h0 = plan_homes(384, 377, 0, 384, cap_c0);
        const Homes h1 = plan_homes(384, 324, 0, 384, cap_c1);
        CHECK(h0.main == 377 && h0.ram == 7 && h0.file == 0);
        CHECK(h1.main == 324 && h1.ram == 60 && h1.file == 0);

        // 2x 16 GB + 192 GB host RAM (whole_room ~160 GiB) on a ~116 GiB model (36 main slots):
        // RAM still leaves >= left + homed headroom per slice, so copies-only (and long-prompt lend_all) is preserved.
        const uint64_t small_whole = 160 * GiB;
        const uint64_t one_small = (58000ull << 20) / 384;
        const int cap_small = (int) (split_ram_share(small_whole, 20, 40) / one_small - 1);
        const Homes hs = plan_homes(384, 36, 0, 384, cap_small);
        CHECK(hs.main == 0 && hs.ram == 384 && hs.file == 0);
    }

    // In a shared memory pool, reserve the card's homes and prompt first. Leave room for a pinned RAM cache
    // when experts spill to the file so async reads and VRAM promotion stay active.
    {
        const uint64_t GiB = 1ull << 30;
        const uint64_t MiB = 1ull << 20;
        auto ram_room = [](uint64_t avail, uint64_t reserve) -> uint64_t {
            const uint64_t above = avail > reserve ? avail - reserve : 0;
            return above - (above + 36) / 37;
        };

        // (a) unified_ram_available never underflows and subtracts main_homes + gpu_reserve exactly
        CHECK(unified_ram_available(110 * GiB, 292, 320 * MiB, 12 * GiB) == 110 * GiB - (292ull * 320 * MiB + 12 * GiB));
        CHECK(unified_ram_available(100 * GiB, 292, 320 * MiB, 12 * GiB) == 0);
        CHECK(unified_ram_available(100 * GiB, 0, 320 * MiB, 12 * GiB) == 88 * GiB);

        // (b) full-fit model on 122 GiB unified memory (e.g. Hy4-flash 78 GiB or Gemma-4 20 GiB):
        // with ram_cap = 0, every expert stays in GPU homes with zero RAM duplication and zero spill.
        CHECK(unified_file_cache_slots(512, 512, 0, 8) == 0);
        const Homes full_u = plan_homes(512, 512, 0, 0, 0);
        CHECK(full_u.main == 512 && full_u.ram == 0 && full_u.file == 0);

        // (c) Carve enough homes for twice top_k pinned RAM slots within the shared budget.
        const uint64_t one_ds = 336277504ull;   // ~320.7 MiB
        const uint64_t avail_ds = 103500ull * MiB;
        const uint64_t gpu_res = 11700ull * MiB;
        const uint64_t ram_res = 2048ull * MiB;
        const int init_homes = (int) ((avail_ds - gpu_res - ram_res) / one_ds);
        CHECK(init_homes > 270 && init_homes < 384);
        const int want_ram = unified_file_cache_slots(384, init_homes, 0, 6);
        CHECK(want_ram == 12);
        const int carve = unified_carve_homes(avail_ds, init_homes, one_ds, one_ds, gpu_res, ram_res, want_ram, 6);
        CHECK(carve > 0 && init_homes - carve >= 6);
        const int final_homes = init_homes - carve;
        const uint64_t rem_avail = unified_ram_available(avail_ds, final_homes, one_ds, gpu_res);
        const uint64_t room = ram_room(rem_avail, ram_res);
        const int ram_slots = (int) (room / one_ds - 1);
        CHECK(ram_slots == want_ram);
        const Homes h_ds = plan_homes(384, final_homes, 0, ram_slots, 0);
        CHECK(h_ds.main == final_homes && h_ds.ram == want_ram && h_ds.file == 384 - final_homes - want_ram);
        // Physical sum check: GPU homes + RAM tier (incl. spare) + GPU prompt reserve + RAM reserve fits inside avail_ds
        const uint64_t phys_used = (uint64_t) h_ds.main * one_ds + (uint64_t) (h_ds.ram + 1) * one_ds + gpu_res + ram_res;
        CHECK(phys_used <= avail_ds);

        // (d) an explicit cache cap leaves ample shared memory for RAM without carving
        CHECK(unified_carve_homes(avail_ds, 100, one_ds, one_ds, gpu_res, ram_res, 12, 6) == 0);
        const uint64_t cap_avail = unified_ram_available(avail_ds, 100, one_ds, gpu_res);
        CHECK(cap_avail > 50 * GiB);

        // (e) tight memory never shrinks main_homes below min_main (top_k) and handles tiny/zero inputs safely
        CHECK(unified_file_cache_slots(384, 6, 0, 6) == 0);
        CHECK(unified_file_cache_slots(384, 20, 0, 6) == 5);   // capped at main_homes / 4
        CHECK(unified_carve_homes(15 * GiB, 10, one_ds, one_ds, gpu_res, ram_res, 12, 6) == 4);
        CHECK(unified_carve_homes(avail_ds, init_homes, one_ds, one_ds, gpu_res, ram_res, 0, 6) == 0);

        // (f) exact ram_tier_room inverse across varied want_ram counts and aligned vs unaligned GPU/RAM blob sizes
        const uint64_t one_gpu_pad = one_ds + 4096;
        for (int w = 1; w <= 32; ++w) {
            const int c = unified_carve_homes(avail_ds, init_homes, one_gpu_pad, one_ds, gpu_res, ram_res, w, 6);
            const int c_fn = unified_carve_homes_by_bytes(
                avail_ds, init_homes, [&](int h) { return (uint64_t) h * one_gpu_pad; }, one_ds, gpu_res, ram_res, w, 6);
            CHECK(c == c_fn);
            const uint64_t rem = unified_ram_available(avail_ds, init_homes - c, one_gpu_pad, gpu_res);
            CHECK(ram_room(rem, ram_res) >= (uint64_t) (w + 1) * one_ds);
            if (c > 0) {
                const uint64_t rem_less = unified_ram_available(avail_ds, init_homes - (c - 1), one_gpu_pad, gpu_res);
                CHECK(ram_room(rem_less, ram_res) < (uint64_t) (w + 1) * one_ds);   // minimal carve, never off by one
            }
        }

        // (g) tiered v8 per-expert unified memory (mixed-rate pack): max-rate one_each is ~410 MiB,
        // while tiered main_homes averages ~293 MiB/slot so 309 homes take ~88.4 GiB rather than ~123.7 GiB.
        // Using actual tiered bytes carves only enough homes for the requested RAM cache.
        const uint64_t one_stq_max = 410ull * MiB;
        const uint64_t avg_stq_slot = 293ull * MiB;
        auto stq_tiered_bytes = [&](int h) -> uint64_t { return h > 0 ? (uint64_t) h * avg_stq_slot : 0; };
        const uint64_t avail_stq = 104500ull * MiB;
        const int stq_init_homes = (int) ((avail_stq - gpu_res - ram_res) / avg_stq_slot);   // ~309
        CHECK(stq_init_homes > 300 && stq_init_homes < 384);
        CHECK((uint64_t) stq_init_homes * one_stq_max > avail_stq);   // uniform estimate would exceed whole pool
        const int stq_want_ram = unified_file_cache_slots(384, stq_init_homes, 0, 6);
        CHECK(stq_want_ram == 12);
        const int stq_carve = unified_carve_homes_by_bytes(
            avail_stq, stq_init_homes, stq_tiered_bytes, one_stq_max, gpu_res, ram_res, stq_want_ram, 6);
        CHECK(stq_carve > 0 && stq_carve < 30);   // carves ~19 tiered homes, NOT ~100 phantom uniform slots
        const int stq_final_homes = stq_init_homes - stq_carve;
        const uint64_t stq_rem = unified_ram_available_bytes(avail_stq, stq_tiered_bytes(stq_final_homes), gpu_res);
        const uint64_t stq_room = ram_room(stq_rem, ram_res);
        const int stq_ram_slots = (int) (stq_room / one_stq_max - 1);
        CHECK(stq_ram_slots == stq_want_ram);
        const uint64_t stq_rem_less =
            unified_ram_available_bytes(avail_stq, stq_tiered_bytes(stq_final_homes + 1), gpu_res);
        CHECK(ram_room(stq_rem_less, ram_res) < (uint64_t) (stq_want_ram + 1) * one_stq_max);   // minimal carve
        const Homes h_stq = plan_homes(384, stq_final_homes, 0, stq_ram_slots, 0);
        CHECK(h_stq.main == stq_final_homes && h_stq.ram == stq_want_ram &&
              h_stq.file == 384 - stq_final_homes - stq_want_ram);
        CHECK(stq_tiered_bytes(h_stq.main) + (uint64_t) (h_stq.ram + 1) * one_stq_max + gpu_res + ram_res <= avail_stq);
        // tight memory respects min_main floor
        CHECK(unified_carve_homes_by_bytes(15 * GiB, 10, stq_tiered_bytes, one_stq_max, gpu_res, ram_res, 12, 6) == 4);
    }

    // discrete-GPU v8 per-expert copies-only threshold (v8_cap_places): tiered main_homes raises the slot count in the
    // same VRAM byte budget, so comparing excess RAM against actual main_homes_bytes keeps the roomy bar byte-consistent.
    {
        const uint64_t GiB = 1ull << 30;
        const uint64_t MiB = 1ull << 20;
        const uint64_t one_max = 400ull * MiB;
        const uint64_t compact_total = 108ull * GiB;   // 384 experts compact in RAM (< 384 * 400 MiB = 150 GiB)
        const uint64_t vram_homes_b = 16ull * GiB;     // 40 uniform homes OR 56 tiered homes in the same 16 GiB VRAM
        auto ram_cap_of = [&](int main_homes, int peer_slots, uint64_t slice_room, uint64_t homes_b) {
            const uint64_t cp = v8_cap_places(384, main_homes, peer_slots, slice_room, compact_total, one_max, homes_b);
            return (int) std::min<uint64_t>(cp > 0 ? cp - 1 : 0, 1u << 20);
        };

        // At excess == vram_homes_b (16 GiB), both uniform (40) and tiered (56) stay copies-only; dividing excess by
        // one_max would have yielded only 40 extra slots and falsely flipped tiered (56) into fixed homes.
        const int cap_eq = ram_cap_of(56, 0, compact_total + vram_homes_b, vram_homes_b);
        const Homes h_eq = plan_homes(384, 56, 0, 384, cap_eq);
        CHECK(h_eq.main == 0 && h_eq.ram == 384 && h_eq.file == 0);

        // One byte below vram_homes_b flips to fixed homes (exact byte boundary).
        const int cap_below = ram_cap_of(56, 0, compact_total + vram_homes_b - 1, vram_homes_b);
        const Homes h_below = plan_homes(384, 56, 0, 384, cap_below);
        CHECK(h_below.main == 56 && h_below.ram == 328 && h_below.file == 0);

        // With peer_slots = 46 (left = 338, left + homed = 394 > 384): excess >= 10/56 of vram_homes_b is roomy.
        const int cap_peer_ok = ram_cap_of(56, 46, compact_total + 4ull * GiB, vram_homes_b);   // 4/16 * 56 = 14 >= 10
        CHECK(plan_homes(384, 56, 46, 338, cap_peer_ok).main == 0);
        const int cap_peer_tight = ram_cap_of(56, 46, compact_total + 2ull * GiB, vram_homes_b);   // 2/16 * 56 = 7 < 10
        CHECK(plan_homes(384, 56, 46, 338, cap_peer_tight).main == 56);

        // Uniform-size v8 model reduces identically to n_expert + 1 + excess / one_max.
        const uint64_t uniform_40 = 40ull * one_max;
        for (uint64_t ex_mib : {0ull, 500ull, 4000ull, 16000ull, 24000ull}) {
            const uint64_t ex = ex_mib * MiB;
            CHECK(v8_cap_places(384, 40, 0, compact_total + ex, compact_total, one_max, uniform_40) ==
                  384ull + 1 + ex / one_max);
        }

        // Below compact_ram_total falls back to slice_room / one_max.
        CHECK(v8_cap_places(384, 56, 0, compact_total - 1, compact_total, one_max, vram_homes_b) ==
              (compact_total - 1) / one_max);
    }

    // the SSD share's rule: a file-only expert and one a read is filling now count as file lookups, a RAM-resident one
    // (including a place an earlier lookup's read filled) does not
    CHECK(file_lookup(false, false));
    CHECK(file_lookup(true, true));
    CHECK(!file_lookup(true, false));

    // the slot state a start keeps free beside the tier: one slot's for a tier that learns, every slot's for a frozen one,
    // and one slot's in both when there is one slot
    CHECK(slot_state_room(200, 1, false) == 200);
    CHECK(slot_state_room(200, 1, true) == 200);
    CHECK(slot_state_room(200, 8, false) == 200);
    CHECK(slot_state_room(200, 8, true) == 1600);
    CHECK(slot_state_room(200, 64, true) == 12800);
    CHECK(slot_state_room(200, 0, true) == 200);

    // lead copies: how many of a layer's copy slots take an expert the second card homes, around the RAM head, the places and the homes:
    CHECK(lead_dup_in_layer(100, 106, 406, 208) == 0);    // fewer copy slots than the RAM head: all of them are the head
    CHECK(lead_dup_in_layer(106, 106, 406, 208) == 0);    // exactly the head
    CHECK(lead_dup_in_layer(107, 106, 406, 208) == 1);
    CHECK(lead_dup_in_layer(208, 106, 406, 208) == 102);  // slots and places agree
    CHECK(lead_dup_in_layer(285, 106, 406, 208) == 102);  // places bind
    CHECK(lead_dup_in_layer(285, 106, 406, 400) == 179);  // slots bind
    CHECK(lead_dup_in_layer(285, 106, 406, 50) == 0);     // places below the head
    CHECK(lead_dup_in_layer(285, 106, 406, 0) == 0 && lead_dup_in_layer(285, 106, 406, -1) == 0);   // -1: a size given
    CHECK(lead_dup_in_layer(500, 106, 100, 1 << 20) == 100);   // never more than the second card homes
    // against the rule the load applies: a peer-homed rank below min(copy slots, places)
    for (int ram : {1, 40, 106}) {
        const Homes h = plan_homes(512, 0, 406, ram, 1 << 20);
        for (int base : {0, 1, 39, 40, 41, 105, 106, 107, 148, 208, 285, 383, 512})
            for (int places : {-1, 0, 1, 40, 106, 107, 150, 208, 285, 512, 1 << 20}) {
                int want = 0;
                for (int r = 0; r < 512; ++r)
                    if (place_of_rank(h, base, r) == Place::Peer && r < std::min(base, places)) ++want;
                CHECK(lead_dup_in_layer(base, h.ram, h.peer, places) == want);
            }
    }
    // the estimate is the load's count: both sums equal the experts the card's slots take past the RAM head
    {
        const int base[] = {285, 285, 285, 255, 273, 261, 202, 196, 219, 166, 178, 166, 184, 172, 202,
                            148, 196, 160, 214, 202, 190, 148, 160, 160, 166, 166, 196, 214, 383};
        const Homes h = plan_homes(512, 0, 406, 106, 208);
        int total = 0, check = 0;
        for (int b : base) {
            total += lead_dup_in_layer(b, h.ram, h.peer, 208);
            check += std::max(0, std::min(b, 208) - h.ram);
        }
        CHECK(total == check);
        // layers differ, so a uniform count (every layer at the widest) is not the load's count
        CHECK(total < (int) (sizeof(base) / sizeof(base[0])) * 102);
        // a layer with fewer slots than the head adds nothing
        CHECK(lead_dup_in_layer(100, h.ram, h.peer, 208) + lead_dup_in_layer(285, h.ram, h.peer, 208) == 102);
    }
    // the free RAM bounds the duplicate: the most places whose bytes fit, from the head up to what is wanted
    {
        const int base[] = {285, 255, 202, 166, 383};
        const auto bytes_for = [&](int places) {
            uint64_t sum = 0;
            for (int b : base) sum += (uint64_t) lead_dup_in_layer(b, 106, 406, places) * 3342336ull;
            return sum;
        };
        CHECK(lead_places_fit(106, 208, 0, bytes_for) == 106);                         // no room: none
        CHECK(lead_places_fit(106, 208, ~0ull, bytes_for) == 208);                     // room to spare: all wanted
        CHECK(lead_places_fit(106, 208, bytes_for(150), bytes_for) == 150);            // exactly 150 places
        CHECK(lead_places_fit(106, 208, bytes_for(150) - 1, bytes_for) == 149);        // a byte short: one fewer
        CHECK(lead_places_fit(106, 208, bytes_for(208) + 1, bytes_for) == 208);
        CHECK(lead_places_fit(106, 106, ~0ull, bytes_for) == 106);                     // nothing wanted past the head
        CHECK(lead_places_fit(106, 50, ~0ull, bytes_for) == 106);                      // never below the head
    }
    // the seed and the restore stamp with the hottest newest, so a lend keeps the hottest and a take-back returns them first
    {
        const uint64_t top = 1000;
        std::vector<uint64_t> st;
        for (int64_t put = 0; put < 208; ++put) st.push_back(seed_stamp(top, put));
        CHECK(st.front() == top && st.back() == top - 207);
        for (size_t i = 1; i < st.size(); ++i) CHECK(st[i] < st[i - 1]);
        std::vector<int> order(st.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = (int) i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return st[(size_t) a] > st[(size_t) b]; });
        for (size_t i = 0; i < order.size(); ++i) CHECK(order[i] == (int) i);   // newest first is rank order
        CHECK(seed_stamp(3, 5) >= 1);   // never 0, which bulk_place reads as no stamp
    }
    // prompt-share tuning budget preserves per-card asymmetric reserves before growing above base_peer
    {
        constexpr uint64_t MiB = 1ull << 20;
        const uint64_t base_peer = 400 * MiB, acc_keep = 400 * MiB;
        // Two peers with identical 2,600 MiB free VRAM and asymmetric reserves {450 MiB, 2,600 MiB}:
        // peer 0 can grow above base_peer while leaving 450 + 400 MiB free; peer 1 is capped at base_peer.
        const uint64_t b0 = peer_share_tune_budget(2600 * MiB, base_peer, 450 * MiB, acc_keep, 0);
        const uint64_t b1 = peer_share_tune_budget(2600 * MiB, base_peer, 2600 * MiB, acc_keep, 0);
        CHECK(b0 == 2150 * MiB);
        CHECK(b1 == base_peer);
        // When post-pin free VRAM is already below the pre-pin reserve, candidates <= base_peer still fit (freeing VRAM)
        // while keeping acc_keep intact, and growth above base_peer stays blocked.
        const uint64_t b_tight = peer_share_tune_budget(359 * MiB, 404 * MiB, 600 * MiB, acc_keep, 0);
        CHECK(b_tight == 363 * MiB && b_tight < 404 * MiB);
        // Prefill keep adds to both acc_keep and grow_keep without double counting.
        const uint64_t b_pf = peer_share_tune_budget(2600 * MiB, base_peer, 450 * MiB, acc_keep, 200 * MiB);
        CHECK(b_pf == 1950 * MiB);
        // Extreme shortage yields 0.
        CHECK(peer_share_tune_budget(100 * MiB, 200 * MiB, 600 * MiB, acc_keep, 0) == 0);
    }
    // explicit --resident-budget-gib warning fires only when available RAM room cuts the budget and leaves experts file-backed
    {
        constexpr uint64_t GiB = 1ull << 30;
        CHECK(!resident_budget_limited_by_ram(0, 8 * GiB, 10));                      // automatic sizing (no explicit budget)
        CHECK(!resident_budget_limited_by_ram(13 * GiB, 8 * GiB, 0));                // all off-card experts fit in RAM
        CHECK(!resident_budget_limited_by_ram(13 * GiB, 13 * GiB, 10));              // user budget itself was the limit
        CHECK(!resident_budget_limited_by_ram(13 * GiB, 20 * GiB, 10));              // ample free RAM above budget
        CHECK(!resident_budget_limited_by_ram(13 * GiB, 8 * GiB, 10, true));         // --diag-tier-ram overrides budget
        CHECK(resident_budget_limited_by_ram(13 * GiB, 9 * GiB, 1));                 // explicit budget cut with file spill
        CHECK(resident_budget_limited_by_ram(13 * GiB, 0, 64));                      // zero available RAM room with spill
    }
    // swap_sizes_of_ranks with include_peer=true covers sizes shared by (Main || Peer) and Ram,
    // including peer-only sizes and copies-only tiers (h.main == 0, h.peer > 0).
    {
        const uint64_t sz[12] = {100, 100, 200, 200, 300, 300, 100, 200, 300, 400, 200, 300};
        const auto at = [&](int r) { return sz[r]; };
        // Main=[0..2) (100), Peer=[2..6) (200, 300), Ram=[6..12) (100, 200, 300, 400)
        const Homes h_both{2, 4, 6, 0};
        const auto main_only = swap_sizes_of_ranks(h_both, 12, at);
        CHECK(main_only == std::vector<uint64_t>({100}));
        const auto with_peer = swap_sizes_of_ranks(h_both, 12, at, 0, true);
        CHECK(with_peer == std::vector<uint64_t>({100, 200, 300}));
        // Copies-only main (h.main == 0, copies == 2): Ram=[0..2) + [6..12), Peer=[2..6) (200, 300)
        const Homes h_copies{0, 4, 8, 0};
        CHECK(swap_sizes_of_ranks(h_copies, 12, at, 2, false).empty());
        CHECK(swap_sizes_of_ranks(h_copies, 12, at, 2, true) == std::vector<uint64_t>({200, 300}));
    }
    // PeerMoveGate: starvation-free round-robin gating when n_layers > cap (7 layers with cap = 6)
    {
        PeerMoveGate g;
        // 6 layers with cap = 6 bypasses the gate completely.
        CHECK(g.allow(5, 6, 6, 6, true));
        CHECK(g.gate == -1 && g.cap_layer == -1);
        // 7 layers with cap = 6: layers 0..5 fill the cap, layer 6 defers and records cap_layer = 6.
        size_t in_flight = 0;
        for (int l = 0; l < 6; ++l) {
            CHECK(g.allow(l, 7, in_flight, 6, false));
            ++in_flight;
        }
        CHECK(!g.allow(6, 7, in_flight, 6, false));
        CHECK(g.cap_layer == 6 && g.gate == -1);
        // Next window after backlog drains: early layers 0..5 yield until layer 6 gets its turn.
        g.next_window();
        CHECK(g.gate == 6 && g.cap_layer == -1);
        in_flight = 0;
        for (int l = 0; l < 6; ++l) CHECK(!g.allow(l, 7, in_flight, 6, false));
        CHECK(g.gate == 6);
        CHECK(g.allow(6, 7, in_flight, 6, false));
        CHECK(g.gate == -1 && g.cap_layer == -1);
        // A busy layer is skipped without tripping cap_layer; subsequent uncapped window lets layer 0 run.
        CHECK(!g.allow(2, 7, 0, 6, true));
        CHECK(g.cap_layer == -1);
        g.next_window();
        CHECK(g.gate == -1);
        CHECK(g.allow(0, 7, 0, 6, false));
        // reset() clears both gate and cap_layer.
        CHECK(!g.allow(6, 7, 6, 6, false));
        CHECK(g.cap_layer == 6);
        g.next_window();
        CHECK(g.gate == 6);
        g.reset();
        CHECK(g.gate == -1 && g.cap_layer == -1);
    }

    // Several layers miss the same window. Remember the first miss even if the backlog
    // persists through a whole window, then resume after a skipped layer and wrap to zero.
    {
        PeerMoveGate g;
        for (int l = 6; l < 15; ++l) CHECK(!g.allow(l, 15, 6, 6, false));
        g.next_window();
        for (int l = 0; l < 15; ++l) CHECK(!g.allow(l, 15, 6, 6, false));
        g.next_window();
        for (int l = 0; l < 6; ++l) CHECK(!g.allow(l, 15, 0, 6, false));
        // Layer 6 has no work this time, so layer 7 must clear the gate.
        for (int l = 7; l < 13; ++l) CHECK(g.allow(l, 15, l - 7, 6, false));
        CHECK(!g.allow(13, 15, 6, 6, false));
        CHECK(!g.allow(14, 15, 6, 6, false));
        g.next_window();
        for (int l = 0; l < 13; ++l) CHECK(!g.allow(l, 15, 0, 6, false));
        CHECK(g.allow(13, 15, 0, 6, false));
        CHECK(g.allow(14, 15, 1, 6, false));
        g.next_window();
        CHECK(g.allow(0, 15, 0, 6, false));
    }

    if (g_fail) return 1;
    std::printf("tier_policy_test: ok\n");
    return 0;
}
