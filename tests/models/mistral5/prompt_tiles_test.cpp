// CPU checks for the bounded prompt staging planner.
#include "basalt/core/tier_policy.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_tiles.hpp"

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
    // Below the full staging floor the tier can still place a permanent home.
    // One extra RAM place lets it retain a copy of the same expert instead.
    const auto fixed = basalt::core::policy::plan_homes(512, 1, 0, 512, 512);
    const auto copies = basalt::core::policy::plan_homes(512, 1, 0, 512, 513);
    check(!tiles::eligible(2, false, fixed.main, false), "do not displace a permanent expert home");
    check(tiles::eligible(2, false, copies.main, false), "two banks of replaceable copies");
    check(!tiles::eligible(2, false, 0, true), "models with adapters keep the ordinary projection path");
    check(!tiles::eligible(1, false, 0, false), "no tiled pass while VRAM is on loan");
    check(!tiles::eligible(2, true, 0, false), "no peer staging through RAM tiles");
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
    // A successful mock loan would hide a violation of frozen placement.
    struct Tier {
        bool fixed = true, partial = true, failed = false;
        int calls = 0;
        bool frozen() const { return fixed; }
        bool partial_lend() const { return partial; }
        bool tier_failed() const { return failed; }
        bool lend(uint64_t, bool scratch) { ++calls; return scratch; }
    } tier;
    const auto borrow = [&](uint64_t bytes) { return tiles::borrow(tier, bytes); };
    check(!tiles::can_borrow(tier), "frozen slots excluded from whole-layer budget");
    check(!request(rows, 512, 0, borrow).experts && !tier.calls, "frozen tier cannot lend");
    const uint64_t fit = work(rows) + basalt::core::cuda_malloc_bytes(2ull * 9 * slot + 4096);
    const auto frozen = request(rows, 512, fit, borrow);
    check(frozen.experts == 8 && frozen.chunks == 1 && !tier.calls, "free memory still usable");
    tier.fixed = false;
    tier.partial = false;
    check(!request(rows, 512, 0, borrow).experts && !tier.calls, "no partial lending");
    tier.partial = true;
    tier.failed = true;
    check(!request(rows, 512, 0, borrow).experts && !tier.calls, "failed tier cannot lend");
    tier.failed = false;
    check(request(rows, 512, 0, borrow).experts == 16 && tier.calls == 1, "ordinary scratch loan");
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
    // A tiled pass has one routing group per slot. A short piece past
    // the last group must start a new pass, even when it fits a stream.
    for (int tail : {1, 16, 17, 321, 512, 4096}) {
        const auto p = request(rows + tail, 512, budget, refuse);
        check(p.chunks == 2 && p.width * p.chunks == rows, "full pass before a short piece");
        const int n = basalt::models::mistral5::pass_chunks(rows + tail, p.width, p.chunks, 0, 16);
        check(n == p.chunks && rows + tail - n * p.width == tail, "no slot without a routing group");
    }
    for (int n = 513; n <= 3 * 16384; ++n) {
        int w = 16384;
        while (w > 512) {
            const int next = tiles::narrower(n, w, 512);
            check(next >= 512 && next < w, "shrinking search terminates");
            w = next;
        }
    }
    std::puts("mistral5 prompt tiles: PASS");
}
