// tests/program/console_stats_test.cpp - the console's per-slot counts (console_stats.hpp) and the expert map's sample
// (core/expert_map.hpp): windows and drafts by position per slot, a round's lookups to every slot in it, a request's
// start from zero, the lines' text; the sample's spread, determinism and counting.
#include "console_stats.hpp"
#include "basalt/core/expert_map.hpp"

#include <cstdio>
#include <set>
#include <string>

using namespace basalt::program::serve;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

void slot_counts() {
    ConsoleStats s;
    s.on = true;
    // a solo window of slot 0: 3 drafts, 2 kept, 3 tokens sent; its lookups are its own
    s.lookups_begin({0, 0, 0, 0, 0});
    s.window(0, 3, 2, 3);
    s.lookups_end({8, 10, 2, 1, 1});
    // a round of slots 0 and 2: both get its lookups
    s.lookups_begin({8, 10, 2, 1, 1});
    s.window(0, 2, 2, 3);
    s.window(2, 1, 0, 1);
    s.lookups_end({14, 20, 5, 1, 4});
    const SlotTally* a = s.slot(0);
    const SlotTally* c = s.slot(2);
    CHECK(a && c && s.slot(1) && s.slot(1)->windows == 0);
    CHECK(a->windows == 2 && a->tokens == 6 && a->positions == 3);
    CHECK(a->offered[0] == 2 && a->offered[1] == 2 && a->offered[2] == 1);
    CHECK(a->accepted[0] == 2 && a->accepted[1] == 2 && a->accepted[2] == 0);
    CHECK(a->look.hits == 14 && a->look.lookups == 20 && a->look.offloaded == 5 && a->look.files == 1 && a->look.peer == 4);
    CHECK(c->look.hits == 6 && c->look.lookups == 10 && c->look.offloaded == 3 && c->look.peer == 3 && c->windows == 1);
    CHECK(s.slot_line(0) == "XSLOT 0 2 6 14 20 5 1 2/2,2/2,0/1 4\n");
    CHECK(s.slot_line(2) == "XSLOT 2 1 1 6 10 3 0 0/1 3\n");
    // the lines of the slots that moved, once
    const std::string lines = s.slot_lines();
    CHECK(lines == s.slot_line(0) + s.slot_line(1) + s.slot_line(2) || lines == s.slot_line(0) + s.slot_line(2));
    CHECK(s.slot_lines().empty());
    // a request starts in slot 0: from zero, and its line goes out
    s.start(0);
    CHECK(s.slot(0)->windows == 0 && s.slot(0)->positions == 0);
    CHECK(s.slot_lines() == "XSLOT 0 0 0 0 0 0 0 - 0\n");
    // accepted never above offered, positions past the table clipped
    s.window(0, 70, 80, 71);
    CHECK(s.slot(0)->positions == SlotTally::kPositions && s.slot(0)->accepted[SlotTally::kPositions - 1] == 1);
    // A shorter window adds to the first 15 positions without losing the rest of a wide lookup.
    for (int offered : {31, 63}) {
        s.start(0);
        s.window(0, offered, offered - 1, offered);
        s.window(0, 15, 15, 16);
        CHECK(s.slot(0)->positions == offered);
        std::string counts;
        for (int j = 0; j < offered - 1; ++j) counts += j < 15 ? "2/2," : "1/1,";
        CHECK(s.slot_line(0).find(counts + "0/1") != std::string::npos);
    }
    // a window outside any round adds no lookups
    s.window(1, 0, 0, 1);
    CHECK(s.slot(1)->look.lookups == 0);
}

void timing() {
    ConsoleStats s;
    const auto t0 = ConsoleStats::Clock::now();
    CHECK(!s.due(t0, true));   // off until STATS
    s.on = true;
    CHECK(s.due(t0, false));
    CHECK(!s.due(t0 + std::chrono::milliseconds(100), false));
    CHECK(s.due(t0 + std::chrono::milliseconds(100), true));
    CHECK(s.due(t0 + std::chrono::milliseconds(700), false));
}

void map_line() {
    CHECK(ConsoleStats::map_line("experts", 20480, {0, 1, 2, 3}, {5, 0, 1, 2}) == "XMAP experts 20480 0123 5,0,1,2\n");
    CHECK(ConsoleStats::map_line("weights", 900, {0, 1}, {0, 0}) == "XMAP weights 900 01 0,0\n");
}

void clusters() {
    using basalt::core::ExpertHome;
    using basalt::core::expert_map_begin;
    using basalt::core::expert_map_cells;
    // 576 cells over every pair, one per pair when fewer; cell c holds [floor(c T / cells), floor((c + 1) T / cells))
    CHECK(expert_map_cells(10240) == 576 && expert_map_cells(24576) == 576 && expert_map_cells(576) == 576);
    CHECK(expert_map_cells(24) == 24 && expert_map_cells(1) == 1 && expert_map_cells(0) == 0);
    CHECK(expert_map_begin(10240, 0) == 0 && expert_map_begin(10240, 1) == 17 && expert_map_begin(10240, 2) == 35);
    CHECK(expert_map_begin(10240, 576) == 10240 && expert_map_begin(24, 7) == 7);

    basalt::core::ExpertMapTally t;
    t.note(0, 16);   // before open: nothing
    CHECK(!t.is_open());
    t.open(40, 256);
    CHECK(t.total() == 10240);
    t.note(0, 16);
    t.note(0, 17);   // pairs 16 and 17: cell 0 holds [0, 17), cell 1 [17, 35)
    t.note(0, 31);
    t.note(0, 32);
    t.note(39, 255);
    std::vector<uint32_t> n;
    t.take(n);
    CHECK(n.size() == 10240 && n[16] == 1 && n[17] == 1 && n[31] == 1 && n[32] == 1 && n[10239] == 1);
    std::vector<uint8_t> h;
    std::vector<uint32_t> r;
    basalt::core::expert_map_build(std::vector<uint8_t>(10240, (uint8_t) ExpertHome::Vram), n, h, r);
    CHECK(h.size() == 576 && r.size() == 576);
    CHECK(r[0] == 1 && r[1] == 3 && r[2] == 0 && r[575] == 1);   // pair 16 | 17, 31, 32 | the last pair
    t.take(n);
    CHECK(n[17] == 0 && n[10239] == 0);   // counts start again

    // Dense lead layer: the first routed pair starts the map, with its own home and count.
    t.open(28, 160);
    t.note(1, 0);
    t.note(27, 159);
    std::vector<uint8_t> pairs;
    auto sample = [&] {
        t.take_routed(pairs, n, [](int l) { return l > 0; }, [](int l, int e) {
            return l == 1 && e == 0 ? ExpertHome::Ram : ExpertHome::Vram;
        });
    };
    sample();
    CHECK(pairs.size() == 4320 && n.size() == pairs.size());
    basalt::core::expert_map_build(pairs, n, h, r);
    CHECK(h.front() == (uint8_t) ExpertHome::Ram && r.front() == 1 && r.back() == 1);
    sample();
    CHECK(n.front() == 0 && n.back() == 0);

    // a cell's home: the slowest tier serving over a quarter of its lookups
    const uint8_t V = (uint8_t) ExpertHome::Vram, P = (uint8_t) ExpertHome::Peer, M = (uint8_t) ExpertHome::Ram,
                  F = (uint8_t) ExpertHome::File;
    {   // 4 pairs, one cell each: every pair in VRAM -> VRAM
        basalt::core::expert_map_build({V, V, V, V}, {5, 5, 5, 5}, h, r);
        CHECK(h.size() == 4 && h[0] == V && h[3] == V && r[1] == 5);
    }
    {   // 1152 pairs, two pairs a cell: cell 0 RAM serves 30% of its lookups -> RAM; cell 1 peer 40 + RAM 10 -> Peer
        std::vector<uint8_t> home(1152, V);
        std::vector<uint32_t> look(1152, 0);
        home[1] = M; look[0] = 70; look[1] = 30;
        home[2] = P; home[3] = M; look[2] = 40; look[3] = 10;
        basalt::core::expert_map_build(home, look, h, r);
        CHECK(h.size() == 576 && h[0] == M && r[0] == 100);
        CHECK(h[1] == P && r[1] == 50);   // 40 of 50 on the peer, 10 (20%) in RAM: RAM is not over a quarter
        look[0] = 76; look[1] = 24;      // 24% in RAM: still under a quarter
        basalt::core::expert_map_build(home, look, h, r);
        CHECK(h[0] == V);
        look[3] = 0; look[0] = 0; look[1] = 0; look[2] = 0;
        home[3] = F; look[3] = 1;        // one lookup of the file pair among nothing: all of the cell's lookups
        basalt::core::expert_map_build(home, look, h, r);
        CHECK(h[1] == F);
    }
    {   // an idle cell falls back to its experts' shares: 1 of 2 in RAM is over a quarter; 1 of 8 is not
        std::vector<uint8_t> home(576 * 8, V);
        home[0] = V; home[1] = M;          // cell 0: 1 RAM of 8 pairs
        for (int p = 8; p < 12; ++p) home[(size_t) p] = M;   // cell 1: 4 RAM of 8
        for (int p = 16; p < 24; ++p) home[(size_t) p] = (p < 20 ? V : F);   // cell 2: 4 VRAM, 4 file
        basalt::core::expert_map_build(home, {}, h, r);
        CHECK(h[0] == V && h[1] == M && h[2] == F);
        CHECK(r[0] == 0 && r[1] == 0);
    }
    {   // 1000 pairs: cell c is [floor(c * 1000 / 576), ...): cell 575 is [998, 1000)
        std::vector<uint8_t> home(1000, V);
        for (int p = 998; p < 1000; ++p) home[(size_t) p] = M;
        basalt::core::expert_map_build(home, {}, h, r);
        CHECK(h.size() == 576 && h[575] == M && h[574] == V && h[0] == V);
    }
}

void weight_slices() {
    using basalt::core::ExpertHome;
    std::vector<uint8_t> h;
    std::vector<uint32_t> r;
    // 3 layers of 1000, 1000, 1000 bytes, the last on a peer: cells of 3000 / 576 bytes
    basalt::core::weight_map_build({1000, 1000, 1000}, {0, 0, 1}, h, r);
    CHECK(h.size() == 576 && r.size() == 576);
    CHECK(h[0] == (uint8_t) ExpertHome::Vram && h[383] == (uint8_t) ExpertHome::Vram);   // byte 1998: still layer 1
    CHECK(h[575] == (uint8_t) ExpertHome::Peer && h[400] == (uint8_t) ExpertHome::Peer);
    for (const uint32_t n : r) CHECK(n == 0);
    // a cell over a boundary: most of its bytes decide, a tie goes to the slower tier
    basalt::core::weight_map_build({2, 2}, {0, 2}, h, r);   // 4 bytes: 4 cells of 1 byte each, none straddles
    CHECK(h.size() == 4 && h[1] == 0 && h[2] == 2);
    basalt::core::weight_map_build({1152, 576, 576}, {0, 0, 3}, h, r);   // cells of 4 bytes
    CHECK(h[0] == 0 && h[288] == 0 && h[287] == 0 && h[575] == 3);
    basalt::core::weight_map_build({3, 3}, {0, 2}, h, r);   // 6 bytes: 6 cells; no tie: cell 3 is the second layer's
    CHECK(h.size() == 6 && h[2] == 0 && h[3] == 2);
    basalt::core::weight_map_build({}, {}, h, r);
    CHECK(h.empty() && r.empty());
}

}  // namespace

int main() {
    slot_counts();
    timing();
    map_line();
    clusters();
    weight_slices();
    if (g_fail) return 1;
    std::printf("console_stats_test: ok\n");
    return 0;
}
