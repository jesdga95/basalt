// The pass's tail: the sum the `basalt load: copy` line announces.  A pure function over the plan's items, so the
// cases are plain: only a start's host file reads count, a count past the bytes leaves nothing, and an unresolved
// kOut cannot underflow the sum.  No stderr involved.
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
    const std::vector<LoadItem> items = {item(100, 0), item(100, 40), item(100, 200), item(100, LoadItem::kOut),
                                         item(50, 50)};
    LoadItem card = item(100, 0);   // a card's read counts on the card's share
    card.dev = (void*) 1;
    LoadItem copied = item(100, 0);   // a memory source is no file read
    copied.from = (const uint8_t*) 1;
    const std::vector<LoadItem> mixed = {items[0], card, copied, items[1]};
    // LoadPlan::add resolves kOut to the destination bytes before the function sees an item; the clamp keeps an
    // unresolved kOut from underflowing the sum if one ever arrives
    if (uncounted_tail_bytes(items) != 160) { std::printf("FAIL the start's uncounted host reads, in full\n"); ++fails; }
    if (uncounted_tail_bytes({item(100, 40)}) != 60) { std::printf("FAIL a counted read leaves its difference\n"); ++fails; }
    if (uncounted_tail_bytes({item(100, 200)}) != 0) { std::printf("FAIL a count past the bytes leaves nothing\n"); ++fails; }
    if (uncounted_tail_bytes({item(100, LoadItem::kOut)}) != 0) { std::printf("FAIL an unresolved kOut leaves nothing\n"); ++fails; }
    if (uncounted_tail_bytes({card}) != 0) { std::printf("FAIL a card's read counts on the card's share\n"); ++fails; }
    if (uncounted_tail_bytes({copied}) != 0) { std::printf("FAIL a memory source is no file read\n"); ++fails; }
    if (uncounted_tail_bytes(mixed) != 160) { std::printf("FAIL only the start's host file reads count\n"); ++fails; }
    if (uncounted_tail_bytes({}) != 0) { std::printf("FAIL nothing queued leaves nothing\n"); ++fails; }
    if (fails == 0) std::printf("ok\n");
    return fails;
}
