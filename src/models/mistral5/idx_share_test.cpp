// src/models/mistral5/idx_share_test.cpp - the sequence-parallel indexer split's shared plan: with the passes two cards
// of different sizes propose, both ranks walk the same groups and their halves cover every row of a group once.
#include "models/mistral5/idx_share.hpp"

#include <cstdio>
#include <vector>

namespace {
using basalt::models::mistral5::idx_share_group_rows;
using basalt::models::mistral5::idx_share_rows;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

// The group starts a rank walks over `rows` rows with `pass` rows a group.
std::vector<int> groups(int rows, int pass) {
    std::vector<int> g;
    for (int g0 = 0; g0 < rows; g0 += pass) g.push_back(g0);
    return g;
}

// Every row of every group selected exactly once by one of the two ranks.
bool covered(int rows, int pass0, int pass1) {
    std::vector<int> owners((size_t) rows, 0);
    for (int rank = 0; rank < 2; ++rank) {
        const int pass = rank == 0 ? pass0 : pass1;
        for (const int g0 : groups(rows, pass)) {
            const int gn = std::min(pass, rows - g0);
            const auto own = idx_share_rows(gn, rank);
            for (int r = own.lo; r < own.hi; ++r) ++owners[(size_t) (g0 + r)];
        }
    }
    for (const int o : owners)
        if (o != 1) return false;
    return true;
}
}  // namespace

int main() {
    // 3840 rows, FP8, 16 attention heads a rank: 120 and 128 multiprocessors propose 1800 and 1920 rows a group.
    expect(!covered(3840, 1800, 1920), "each card's own pass leaves rows without ids (the bug the shared plan fixes)");
    const int shared = idx_share_group_rows(1800, 1920);
    expect(shared == 1800 && idx_share_group_rows(1920, 1800) == 1800, "the plan is the smaller pass on both ranks");
    expect(groups(3840, shared) == groups(3840, idx_share_group_rows(1920, 1800)), "both ranks walk the same groups");
    for (const int rows : {64, 65, 96, 1000, 2048, 3840, 8671, 16384})
        for (const int pass : {64, 96, 1800, 1920, 2048}) expect(covered(rows, pass, pass), "one plan covers every row once");
    for (const int gn : {64, 65, 95, 96, 2048}) {
        const auto a = idx_share_rows(gn, 0), b = idx_share_rows(gn, 1);
        expect(a.lo == 0 && a.hi == b.lo && b.hi == gn && a.hi % 32 == 0, "rank 0 takes whole 32-row groups first");
    }
    if (failures) return 1;
    std::printf("mistral5_idx_share_test: all passed\n");
    return 0;
}
