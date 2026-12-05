// tests/program/prompt_checkpoint_test.cpp - the prompt checkpoint grid, the previous-turn boundary, and the
// retention policy that keeps a near-tail checkpoint from crowding out the chain.
#include "basalt/core/prompt_checkpoint_grid.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/program/message_boundary.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

using basalt::core::next_periodic_checkpoint;
using basalt::program::message_checkpoint_boundary;
using basalt::program::conv_cache::eviction_victim;
using basalt::program::conv_cache::spread_victim;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
constexpr int64_t kNone = std::numeric_limits<int64_t>::max();
}  // namespace

int run_prompt_checkpoint_test() {
    std::printf("prompt_checkpoint_test\n");
    {
        check(next_periodic_checkpoint(0, 0, 16384) == 16384, "the first grid point after the anchor");
        check(next_periodic_checkpoint(0, 15412, 16384) == 16384, "a chunk end before the grid point waits for it");
        check(next_periodic_checkpoint(0, 16384, 16384) == 32768, "a checkpoint on a grid point moves to the next one");
        check(next_periodic_checkpoint(1000, 1000, 16384) == 17384, "the grid is anchored at the resumed prefix");
        check(next_periodic_checkpoint(1000, 17384, 16384) == 33768, "after an anchored grid point");
        check(next_periodic_checkpoint(0, 0, 0) == kNone, "spacing off: no next point");
        check(next_periodic_checkpoint(-1, 0, 16384) == kNone, "no anchor: no next point");
        check(next_periodic_checkpoint(kNone - 2, kNone - 2, 5) == kNone, "past the range: no next point");
    }
    {
        std::vector<int64_t> ids(20, 0);
        constexpr int64_t turn = 7;
        ids[5] = turn;
        ids[10] = turn;
        check(message_checkpoint_boundary(ids, 0, 10, turn, 4, 10) == 5, "the previous turn boundary is selected");
        check(message_checkpoint_boundary(ids, 0, 10, turn, 6, 10) == -1, "a prefix shorter than min_prefix is refused");
        check(message_checkpoint_boundary(ids, 0, 10, turn, 4, 4) == -1, "a tail longer than max_tail is refused");
        check(message_checkpoint_boundary(ids, 5, 10, turn, 4, 10) == -1, "a boundary at or before resume is refused");
        check(message_checkpoint_boundary(ids, 0, 11, turn, 4, 10) == -1, "turn_at must hold the turn token");
        ids[15] = turn;
        check(message_checkpoint_boundary(ids, 0, 15, turn, 4, 10) == 10, "the nearest previous turn boundary wins");
        check(message_checkpoint_boundary(ids, 0, 10, -1, 4, 10) == -1, "no turn token: off");
    }
    {
        const std::vector<uint64_t> stamps = {1, 2, 3, 4};
        const bool tail[] = {false, true, false, false};
        check(eviction_victim(stamps.data(), stamps.size(), 3, tail) == 1, "the near-tail checkpoint leaves first");
        const bool newest_tail[] = {false, false, false, true};
        check(eviction_victim(stamps.data(), stamps.size(), 3, newest_tail) == 1,
              "the newest checkpoint is never the tail victim");
    }
    {
        const std::vector<uint64_t> stamps = {1, 9, 2, 3};
        const bool pinned[] = {false, false, true, false};
        check(eviction_victim(stamps.data(), stamps.size(), 3, nullptr, pinned) == 3,
              "a pinned checkpoint is skipped for the oldest unpinned one");
        const bool all_pinned[] = {false, true, true, true};
        check(eviction_victim(stamps.data(), stamps.size(), 3, nullptr, all_pinned) == 2,
              "when every leaf is pinned, the oldest pinned one leaves");
    }
    {
        const std::vector<uint64_t> stamps = {1, 2, 3, 4};
        const std::vector<int64_t> lens = {0, 10, 21, 30, 40};
        check(spread_victim(lens.data(), stamps.data(), lens.size(), 4, nullptr, nullptr) == 1,
              "spread drops the point whose removal leaves the smallest relative gap");
        const bool tail[] = {false, false, true, false, false};
        check(spread_victim(lens.data(), stamps.data(), lens.size(), 4, tail, nullptr) == 2,
              "spread still takes the near-tail point first");
        const bool pinned[] = {false, true, false, false, false};
        check(spread_victim(lens.data(), stamps.data(), lens.size(), 4, nullptr, pinned) == 2,
              "spread never takes a pinned point");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
