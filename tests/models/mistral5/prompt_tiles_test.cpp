// CPU checks for the bounded prompt staging planner.
#include "models/mistral5/prompt_tiles.hpp"
#include "models/mistral5/prompt_replay.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
namespace tiles = basalt::models::mistral5::tiles;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "prompt tiles: %s\n", what);
        std::exit(1);
    }
}
}  // namespace

int main() {
    constexpr uint64_t slot = 3ull << 20;
    constexpr int rows = 8192;
    const auto bytes = [](int chunks, uint64_t activation) {
        return tiles::extra_bytes(chunks, 512, 9216, 10, 768, 512, activation, 3);
    };
    check(bytes(1, 0) == 0, "first chunk uses the base allocation");
    check(bytes(2, 1024) == 512ull * (9216 * 4 + 8 + 10 * (768 * 4 + 12)) + 1024 + 513 * 4 + (14ull << 20),
          "short pass includes allocation slack");
    check(bytes(5, 1024) * 3 == bytes(4, 1024) * 4, "long passes pay per extra chunk");
    check(bytes(4, 1025) - bytes(4, 1024) == 3 * 512, "activation allocation crosses a page boundary");
    const auto work = [](int width) { return (uint64_t) width << 18; };
    const auto extra = [](int n, int width) { return (uint64_t) (n - 1) * width << 16; };
    const auto refuse = [](uint64_t) { return false; };
    const auto request = [&](int length, int off, uint64_t available, auto borrow) {
        return tiles::plan(length, rows, 512, 16, off, slot, available, work, extra, borrow);
    };
    check(!request(rows, 512, 0, refuse).experts, "no room and no loan");
    check(!request(rows, 0, 4ull << 30, refuse).experts, "all experts resident");
    for (int width : {8, 16, 32, 64}) {
        const uint64_t need = work(rows) + basalt::core::cuda_malloc_bytes(2ull * (width + 1) * slot + 4096);
        const auto p = request(rows, 512, need, refuse);
        check(p.experts == width && p.chunks == 1 && p.width == rows, "exact staging boundary");
        const auto less = request(rows, 512, need - 1, refuse);
        check(less.chunks != 1 || less.experts < width, "one byte short");
        for (int e = 0; e < 512; ++e) {
            const int bank = tiles::bank(e, width);
            check(bank == 0 || bank == 1, "bank bounds");
            check(tiles::bank(e + width, width) != bank, "alternate copy and product");
        }
    }
    const uint64_t budget = work(rows / 2) + extra(2, rows / 2) + (128ull << 20);
    int accepted = 0;
    const auto loan = request(rows, 512, 0, [&](uint64_t bytes) {
        if (bytes > budget) return false;
        ++accepted;
        return true;
    });
    check(loan.chunks == 2 && loan.width == rows / 2 && loan.experts == 16 && accepted == 1, "one successful loan");
    check(loan.extra + work(loan.width) + loan.staging <= budget, "include all scratch in loan");
    check(!request(rows / 2 + 16, 512, budget, refuse).experts, "leave a window-sized tail to decode");
    for (int n = 513; n <= 3 * 16384; ++n) {
        int w = 16384;
        while (w > 512) {
            const int next = tiles::narrower(n, w, 512);
            check(next >= 512 && next < w, "shrinking search terminates");
            w = next;
        }
    }
    // Each layer has 50 valid rows and a padded stride. On the first, one
    // repeat outranks the tied singletons. On the second, ignore a dropped ID.
    int32_t ids[2 * 64] = {};
    for (int i = 0; i < 49; ++i) ids[i] = i;
    ids[49] = 48;
    std::fill_n(ids + 50, 14, 47);
    std::fill_n(ids + 64, 50, 49);
    ids[64] = -1;
    const auto hot = basalt::models::mistral5::replay_candidates(ids, 64, 50, 2, 50);
    check(hot.size() == 100 && std::count(hot.begin(), hot.begin() + 50, 1) == 48, "bounded replay");
    check(hot[46] && !hot[47] && hot[48] && !hot[49], "rank by use, then ID, excluding padding");
    check(hot[99] && std::count(hot.begin() + 50, hot.end(), 1) == 1, "independent layers");
    const int32_t one[] = {1, -1};
    const auto small = basalt::models::mistral5::replay_candidates(one, 2, 2, 1, 2);
    check(!small[0] && small[1], "short replay");
    std::puts("mistral5 prompt tiles: PASS");
}
