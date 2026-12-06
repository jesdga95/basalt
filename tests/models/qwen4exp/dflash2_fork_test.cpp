// tests/models/qwen4exp/dflash2_fork_test.cpp - when a DFlash 2 commit runs beside the draft that follows it: lane 0 only,
// with the draft's views in its buffers, at most one group of rows, and its rows plus a block apart in the ring; and when a
// block's ring cells are apart from a commit's (host only).
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include <cstdio>

using namespace basalt::core;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using D = Dflash2Drafter;
    const int G = basalt::kernels::wgemm::kRows, B = 8;
    const int64_t cap = 2048 + 64;
    check(D::forks(0, true, 1, B, cap) && D::forks(0, true, G, B, cap), "lane 0, one to a group of rows, forks");
    check(!D::forks(1, true, 8, B, cap), "lane 1 (a prompt read) never forks");
    check(!D::forks(0, false, 8, B, cap), "without the draft's views a commit runs serially");
    check(!D::forks(0, true, G + 1, B, cap), "more than a group of rows runs serially");
    check(!D::forks(0, true, G, B, G + 1) && D::forks(0, true, G - B, B, G) && !D::forks(0, true, G - B + 1, B, G),
          "a group and a block past a small ring's cells runs serially");

    // a block right after the commit's rows, in rings of several sizes
    check(D::cells_apart(0, G, G, B, G + B) && !D::cells_apart(0, G, G, B, G + B - 1), "a block after the rows, ring edge");
    check(D::cells_apart(4000, 8, 4008, B, cap) && D::cells_apart(cap - 3, 8, cap + 5, B, cap),
          "a block after the rows across the ring's wrap");
    check(!D::cells_apart(100, 8, 104, B, cap) && !D::cells_apart(100, 8, 96, B, cap), "overlapping positions share cells");
    check(D::cells_apart(100, 8, 92, B, cap) && !D::cells_apart(100, 8, 92, B, 15), "a block before the rows");
    check(!D::cells_apart(0, 8, cap, B, cap) && !D::cells_apart(0, 8, cap + 7, B, cap), "a block a ring later lands on the rows");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
