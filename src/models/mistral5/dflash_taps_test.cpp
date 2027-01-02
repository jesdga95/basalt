// src/models/mistral5/dflash_taps_test.cpp - the rows of a prompt pass the block drafter taps (dflash_taps.hpp): the
// chunks' parts are the pass's last rows, each once and in order, however the pass is cut into chunks.
#include "models/mistral5/dflash_taps.hpp"

#include <cstdio>
#include <vector>

namespace {

using basalt::models::mistral5::tap_span;
using basalt::models::mistral5::TapSpan;

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

bool same(const TapSpan& a, int row0, int rows, int to) { return a.row0 == row0 && a.rows == rows && a.to == to; }

// A pass of `rows` rows in chunks of `R`: every kept row lands once, kept row i being the pass's row rows - kept + i.
bool covers(int rows, int R, int keep) {
    const int kept = std::min(rows, keep);
    std::vector<int> at((size_t) kept, -1);
    for (int first = 0; first < rows; first += R) {
        const TapSpan t = tap_span(first, std::min(R, rows - first), rows, keep);
        for (int i = 0; i < t.rows; ++i) {
            if (t.to + i < 0 || t.to + i >= kept || at[(size_t) (t.to + i)] != -1) return false;
            at[(size_t) (t.to + i)] = first + t.row0 + i;
        }
    }
    for (int i = 0; i < kept; ++i)
        if (at[(size_t) i] != rows - kept + i) return false;
    return true;
}

}  // namespace

int main() {
    // a pass shorter than what is kept: every row, where it stands
    check(same(tap_span(0, 600, 600, 2112), 0, 600, 0), "a short pass keeps all of its one chunk");
    check(same(tap_span(512, 88, 600, 2112), 0, 88, 512), "and its later chunk follows the first");
    check(same(tap_span(0, 2112, 2112, 2112), 0, 2112, 0), "a pass of exactly the kept rows");

    // a longer pass: only its last rows
    check(same(tap_span(0, 16384, 16384, 2112), 14272, 2112, 0), "one chunk: its last rows");
    check(same(tap_span(0, 8192, 16384, 2112), 0, 0, 0), "a chunk before the kept rows has none");
    check(same(tap_span(8192, 8192, 16384, 2112), 6080, 2112, 0), "the last chunk holds them all");

    // the kept rows begin inside a chunk and run on into the next
    check(same(tap_span(0, 4096, 5000, 2112), 2888, 1208, 0), "the chunk the kept rows begin in");
    check(same(tap_span(4096, 904, 5000, 2112), 0, 904, 1208), "the chunk after it");
    check(same(tap_span(0, 2888, 5000, 2112), 0, 0, 0), "a chunk that ends where the kept rows begin");

    // nothing kept (no drafter)
    check(same(tap_span(0, 600, 600, 0), 0, 0, 0), "nothing is kept of one chunk");
    check(same(tap_span(512, 88, 600, 0), 0, 0, 0), "nor of a pass's last chunk");
    // pictures sharing a pass: each has a chunk of its own, so a chunk's first row is not the rows before it
    check(same(tap_span(1024, 660, 1320, 0), 0, 0, 0), "nor of a second picture's chunk");
    check(same(tap_span(2048, 660, 1980, 0), 0, 0, 0), "nor of one that begins past the pass's rows");

    for (const int rows : {1, 17, 2111, 2112, 2113, 4096, 5000, 16384, 20480, 49152})
        for (const int R : {512, 1000, 4096, 16384})
            for (const int keep : {1, 16, 2112})
                check(covers(rows, R, keep), "the chunks' parts are the pass's last rows, each once");

    if (g_fail != 0) return 1;
    std::printf("dflash_taps_test: ok\n");
    return 0;
}
