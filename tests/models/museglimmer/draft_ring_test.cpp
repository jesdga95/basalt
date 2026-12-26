// tests/models/museglimmer/draft_ring_test.cpp - what a DFlash 2 ring still holds (drafter.hpp's note_* functions) against a
// ring of labelled cells: commits of 1 to 64 rows, rejected rows, a draft's own block, rewinds, jumps; when a lone session's
// block may replay from a graph over it, and what makes a graph another pass's. CPU only.
#include "models/museglimmer/drafter.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

struct Cell {
    int64_t pos = -1;
    int64_t row = -1;   ///< the commit that wrote it, or -2: a draft block's own row
};

// The ring as the card holds it, beside `text`: the commit whose row the conversation has at each position.
struct Ring {
    DraftState ds;
    std::vector<Cell> cells;
    std::vector<int64_t> text;
    int64_t len = 0;      ///< the conversation's tokens: a window's rejected rows lie past it, below ds.end
    int64_t serial = 0;

    explicit Ring(int64_t n) : cells((size_t) n) {
        ds.cells = n;
        note_reset(ds, 0);
    }
    // A window's n rows from pos, of which the conversation keeps `kept` (all by default).
    void commit(int64_t pos, int n, int kept = -1) {
        ++serial;
        text.resize((size_t) pos + (size_t) n);
        for (int64_t p = pos; p < pos + n; ++p) cells[(size_t) (p % ds.cells)] = {p, serial}, text[(size_t) p] = serial;
        note_commit(ds, pos, n);
        len = pos + (kept < 0 ? n : kept);
    }
    void rewind(int64_t pos) {
        note_rewind(ds, pos);
        len = pos;
    }
    void reset(int64_t pos) {
        text.resize((size_t) std::max(pos, len));
        note_reset(ds, pos);
        len = pos;
    }
    void block(int64_t pos, int b) {
        for (int64_t p = pos; p < pos + b; ++p) cells[(size_t) (p % ds.cells)] = {p, -2};
        note_written(ds, pos + b);
    }
    // the cells of positions [lo, hi) are the conversation's own rows
    bool owns(int64_t lo, int64_t hi) const {
        for (int64_t p = lo; p < hi; ++p) {
            const Cell& c = cells[(size_t) (p % ds.cells)];
            if (c.pos != p || c.row != text[(size_t) p]) return false;
        }
        return true;
    }
    // every position the drafter may read, [from, end) below the conversation's end, is the conversation's own row
    bool sound() const {
        return ds.from <= ds.end && ds.end - ds.from <= ds.cells && owns(ds.from, std::min(ds.end, len));
    }
};

}  // namespace

int main() {
    constexpr int64_t kWindow = 2048, kCells = kWindow + kBatchRows;
    {
        Ring r(kCells);
        for (int64_t p = 0; p < 3 * kCells; p += 64) r.commit(p, 64);
        const int64_t end = r.ds.end;
        r.ds.pending = 2;
        r.ds.tree_ready = true;
        r.ds.tree_offered = 2;
        r.rewind(end - 100);
        check(!r.ds.pending && !r.ds.tree_ready && !r.ds.tree_offered, "a rewind drops the offer even when it keeps context");
        check(r.sound() && r.ds.from == end - kCells && r.ds.end == end - 100, "a rewind on a wrapped ring keeps what no later row wrote over");
        r.rewind(end - 700);
        check(r.sound() && r.ds.from == end - kCells, "a second rewind is bounded by the farthest row, not by the first rewind");
        r.commit(end - 700, 5);
        check(r.sound() && r.ds.from == end - kCells, "rows behind the farthest one cost the ring nothing");
        r.rewind(end - kCells);
        check(r.ds.from == r.ds.end, "a rewind to before the ring's rows leaves it empty");
    }
    {
        Ring r(kCells);
        for (int64_t p = 0; p < 3 * kCells; p += 64) r.commit(p, 64);
        const int64_t end = r.ds.end;
        r.block(end, 16);
        r.rewind(end - 200);
        check(r.sound() && r.ds.from == end + 16 - kCells, "a draft's own rows count as written though no window committed them");
    }
    {
        Ring r(kCells);
        for (int64_t p = 0; p < 4992; p += 64) r.commit(p, 64);
        r.commit(4992, 64, 8);   // 56 rows rejected
        r.rewind(4500);
        check(r.sound() && r.ds.from == 4992 + 64 - kCells && r.ds.end == 4500, "rejected rows count as written");
    }
    {
        Ring r(kCells);
        for (int64_t p = 0; p < 2 * kCells; p += 64) r.commit(p, 64);
        r.reset(5000);
        check(r.ds.from == 5000 && r.ds.end == 5000, "a restored conversation starts empty");
        r.rewind(4000);
        check(r.ds.from == 4000 && r.ds.end == 4000, "and a rewind below it finds nothing");
        note_rewind(r.ds, 6000);
        check(r.ds.from == 6000 && r.ds.end == 6000, "nor does a position past the last row");
    }
    {
        check(can_graph_draft(0, 1, kWindow) && can_graph_draft(0, 3 * kWindow, kWindow),
              "over the whole text a block replays at any position");
        check(can_graph_draft(100, 99 + kWindow, kWindow) && !can_graph_draft(101, 99 + kWindow, kWindow),
              "over a part of it while the rings hold the block's whole window, to the row");
        check(!can_graph_draft(5, 6, kWindow), "and not on rings begun inside the first window");
    }
    {
        Ring r(kCells);
        for (int64_t p = 0; p < 3 * kCells; p += 64) r.commit(p, 64);
        const int64_t end = r.ds.end;
        r.block(end, 16);
        check(can_graph_draft(r.ds.from, end, kWindow), "a block at the end of a wrapped ring replays");
        r.rewind(end - 200);
        check(!can_graph_draft(r.ds.from, r.len, kWindow), "a rewind that leaves less than the window does not");
        while (r.len < end && !can_graph_draft(r.ds.from, r.len, kWindow)) r.commit(r.len, 1);
        check(r.sound() && r.len < end && r.len == r.ds.from + kWindow - 1, "until the rows after it fill the window again");
    }
    {
        uint16_t cell[4] = {};
        DraftScratch scratch, other;
        DraftState ds;
        ds.cells = kCells;
        ds.dk = {cell, cell + 1}, ds.dv = {cell + 2, cell + 3};
        SoloGraph g;
        check(!g.holds(ds, &scratch, 16, 15), "a graph never bound holds no pass");
        g.bind(ds, &scratch, 16, 15);
        g.warm = g.failed = true;
        note_commit(ds, 0, 64);
        note_rewind(ds, 10);
        check(g.holds(ds, &scratch, 16, 15), "commits and rewinds leave a graph its pass");
        check(!g.holds(ds, &other, 16, 15), "another scratch does not");
        check(!g.holds(ds, &scratch, 15, 15) && !g.holds(ds, &scratch, 16, 14), "nor another number of rows, or of head rows");
        DraftState keys = ds, values = ds;
        keys.dk[1] = cell, values.dv[0] = cell;
        check(!g.holds(keys, &scratch, 16, 15) && !g.holds(values, &scratch, 16, 15), "nor another ring of one layer's keys or values");
        g.bind(keys, &scratch, 16, 15);
        check(g.holds(keys, &scratch, 16, 15) && !g.holds(ds, &scratch, 16, 15) && !g.warm && !g.failed && !g.graph.valid(),
              "bound to the new rings it starts over");
        g.bind(ds, &scratch, 16, 15, 32);
        check(g.holds(ds, &scratch, 16, 15, 32) && !g.holds(ds, &scratch, 16, 15, 64) && !g.holds(ds, &scratch, 16, 15),
              "a graph bound for one tree cap holds no pass for another cap");
    }
    bool sound = true, whole = true;
    int64_t kept = 0, replays = 0, direct = 0;
    std::mt19937 rng(7);
    const auto pick = [&](int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); };
    for (int run = 0; run < 200 && sound; ++run) {
        const int64_t cells = run % 2 ? kCells : 96 + 64;   // the small ring wraps every few steps
        Ring r(cells);
        r.commit(0, (int) pick(1, 64));
        for (int step = 0; step < 400 && sound; ++step) {
            const int64_t end = r.len;
            switch (pick(0, 5)) {
                case 0: r.commit(end, (int) pick(1, 64)); break;
                case 1: {   // a window with rejected rows
                    const int n = (int) pick(1, 64);
                    r.commit(end, n, (int) pick(1, n));
                    break;
                }
                case 2:
                case 3: {   // a draft and its window, or a draft alone
                    if (end <= r.ds.from || end > r.ds.end) break;
                    r.block(end, (int) pick(2, 16));
                    const int64_t window = cells - kBatchRows;   // (a graph's block reads its window whatever `from` is)
                    if (can_graph_draft(r.ds.from, end, window)) {
                        whole = whole && r.owns(std::max<int64_t>(0, end - window + 1), end);
                        ++replays;
                    } else {
                        ++direct;
                    }
                    const int n = (int) pick(1, 16);
                    if (pick(0, 3)) r.commit(end, n, (int) pick(1, n));
                    break;
                }
                case 4: {
                    const int64_t to = std::max<int64_t>(0, end - pick(0, cells + 40));
                    r.rewind(to);
                    kept += r.ds.end - r.ds.from;
                    break;
                }
                default: if (pick(0, 40) == 0) r.reset(end); break;
            }
            sound = r.sound();
        }
    }
    check(sound, "80000 random commits, drafts and rewinds never offer a cell another row wrote");
    check(kept > 0, "and rewinds do keep context");
    check(whole && replays > 0 && direct > 0, "a block that may replay has every row of its window in the ring");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
