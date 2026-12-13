// The pass's tail: the sum the `basalt load: copy` line announces.  A pure function over the plan's items, so the
// cases are plain: one item queued in several pieces counts once, `count > bytes` leaves nothing behind, and a
// fully counted pass has no tail.  No stderr involved.
#include "basalt/core/loader.hpp"

#include <cstdio>
#include <vector>

using basalt::core::LoadItem;
using basalt::core::uncounted_tail_bytes;

namespace {

LoadItem item(uint64_t bytes, uint64_t count) {
    LoadItem it;
    it.bytes = bytes;
    it.count = count;
    return it;
}

}  // namespace

int run_load_progress_tail_test() {
    int fails = 0;
    const std::vector<LoadItem> items = {item(100, 0), item(100, 40), item(100, 200), item(50, 50)};
    if (uncounted_tail_bytes(items, {0, 0, 0}) != 100) { std::printf("FAIL one item queued in pieces counts once\n"); ++fails; }
    if (uncounted_tail_bytes(items, {1}) != 60) { std::printf("FAIL a counted item leaves its difference\n"); ++fails; }
    if (uncounted_tail_bytes(items, {2}) != 0) { std::printf("FAIL a count past the bytes leaves nothing\n"); ++fails; }
    if (uncounted_tail_bytes(items, {3}) != 0) { std::printf("FAIL a fully counted item leaves nothing\n"); ++fails; }
    if (uncounted_tail_bytes(items, {0, 1, 0, 3}) != 160) { std::printf("FAIL several items, one repeated\n"); ++fails; }
    if (uncounted_tail_bytes(items, {}) != 0) { std::printf("FAIL nothing queued leaves nothing\n"); ++fails; }
    if (fails == 0) std::printf("ok\n");
    return fails;
}
