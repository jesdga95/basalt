// tests/core/lead_keep_test.cpp - which copies a lend keeps and a take-back brings back first in a lead-copies tier.
#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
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

struct Copy {
    bool ram_homed;
    uint64_t stamp;
};

// the copies a lend keeps: the first `keep` of the layer's copies in the order the tier sorts them
static int kept_ram_homed(std::vector<Copy> held, size_t keep, bool by_home) {
    std::stable_sort(held.begin(), held.end(), [&](const Copy& a, const Copy& b) {
        return copy_first(by_home && a.ram_homed, a.stamp, by_home && b.ram_homed, b.stamp);
    });
    int n = 0;
    for (size_t i = 0; i < std::min(keep, held.size()); ++i) n += held[i].ram_homed;
    return n;
}

int main() {
    // the rule: an expert only RAM homes first, whatever its use; among the same kind the more recent first
    CHECK(copy_first(true, 1, false, 100));
    CHECK(!copy_first(false, 100, true, 1));
    CHECK(copy_first(false, 5, false, 4) && !copy_first(false, 4, false, 5));
    CHECK(copy_first(true, 5, true, 4) && !copy_first(true, 4, true, 5));
    CHECK(!copy_first(true, 7, true, 7) && !copy_first(false, 7, false, 7));   // a tie is neither first

    // a strict weak order over every kind and stamp: never both first, never a cycle
    for (int a = 0; a < 8; ++a)
        for (int b = 0; b < 8; ++b)
            for (int c = 0; c < 8; ++c) {
                const bool ha = a & 1, hb = b & 1, hc = c & 1;
                const uint64_t sa = (uint64_t) (a >> 1), sb = (uint64_t) (b >> 1), sc = (uint64_t) (c >> 1);
                CHECK(!(copy_first(ha, sa, hb, sb) && copy_first(hb, sb, ha, sa)));
                CHECK(!(copy_first(ha, sa, hb, sb) && copy_first(hb, sb, hc, sc)) || copy_first(ha, sa, hc, sc));
            }

    // a layer of 208 copies: the 106 experts only RAM homes were used long ago, the 102 the second card also holds just now
    std::vector<Copy> layer;
    for (uint64_t i = 0; i < 106; ++i) layer.push_back({true, 1 + i});
    for (uint64_t i = 0; i < 102; ++i) layer.push_back({false, 200 + i});
    // a lend that leaves 175 slots keeps every expert only RAM homes; by use alone it would send 33 of them to the CPU
    CHECK(kept_ram_homed(layer, 175, true) == 106);
    CHECK(kept_ram_homed(layer, 175, false) == 73);
    CHECK(kept_ram_homed(layer, 106, true) == 106);   // a lend down to the RAM head keeps all of it
    CHECK(kept_ram_homed(layer, 50, true) == 50);     // below it, the recent of them

    // without lead copies no expert is flagged and the order is the recency alone
    std::vector<Copy> plain;
    for (uint64_t i = 0; i < 64; ++i) plain.push_back({false, (i * 37) % 101});
    std::vector<Copy> by_use = plain;
    std::stable_sort(by_use.begin(), by_use.end(), [](const Copy& a, const Copy& b) { return a.stamp > b.stamp; });
    std::stable_sort(plain.begin(), plain.end(), [](const Copy& a, const Copy& b) { return copy_first(a.ram_homed, a.stamp, b.ram_homed, b.stamp); });
    for (size_t i = 0; i < plain.size(); ++i) CHECK(plain[i].stamp == by_use[i].stamp);

    // seeded with seed_stamp (hottest newest) before any decode, a lend keeps RAM-homed experts in rank order
    // and fills the remaining slots with the hottest duplicated peer experts
    {
        const uint64_t top = 1000;
        std::vector<Copy> seeded;
        for (int r = 0; r < 208; ++r) seeded.push_back({r < 106, seed_stamp(top, r)});
        CHECK(seeded[0].stamp > seeded[1].stamp);
        CHECK(kept_ram_homed(seeded, 150, true) == 106);
        CHECK(kept_ram_homed(seeded, 80, true) == 80);
        // even if a peer duplicate is stamped newer than the RAM head, copy_first keeps all RAM-homed experts
        for (int r = 106; r < 208; ++r) seeded[(size_t) r].stamp = top + (uint64_t) (r - 105);
        CHECK(kept_ram_homed(seeded, 150, true) == 106);
        CHECK(kept_ram_homed(seeded, 150, false) == 48);
    }

    if (g_fail) return 1;
    std::printf("lead_keep_test: ok\n");
    return 0;
}
