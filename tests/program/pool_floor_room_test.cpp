// The room of a KV floor on one card of qwen4exp's elastic KV and the cache cut that makes it (pool_floor_room.hpp, CPU
// only), on a cache laid out as core::ExpertCache lays its segments: large ones, then granules over the elastic tail.
// Every count of tokens that fits the room has a cut that frees its pages and leaves the cache its floor, and one token
// more does not fit: the count a refusal names starts, and the next is refused.
#include "pool_floor_room.hpp"

#include "basalt/core/kv_floor.hpp"

#include <cstdio>
#include <vector>

namespace {
using namespace basalt::models::qwen4exp::serve;
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

constexpr int64_t kMiB = 1 << 20, kG = 2 * kMiB, kBlob = 1700000;   // a granule, an expert's slot

// a cache of `head` large segments of `big` bytes and `tail` granules, the first `mapped` segments backed
struct FakeCache {
    std::vector<int64_t> off, size;
    int64_t mapped_segs = 0;
    FakeCache(int head, int64_t big, int tail) {
        int64_t at = 0;
        for (int i = 0; i < head + tail; ++i) {
            off.push_back(at);
            size.push_back(i < head ? big : kG);
            at += size.back();
        }
        mapped_segs = (int64_t) off.size();
    }
    int64_t mapped() const { return mapped_segs > 0 ? off[(size_t) mapped_segs - 1] + size[(size_t) mapped_segs - 1] : 0; }
    // the rules of core::ExpertCache::seg_start_below, slots_after_shrink and shrink
    int64_t start_below(int64_t pos) const {
        int64_t best = -1;
        for (int64_t i = 0; i < mapped_segs; ++i)
            if (off[(size_t) i] < pos) best = off[(size_t) i];
        return best;
    }
    int64_t kept(int64_t keep_bytes) const {
        int64_t keep = 0;
        while (keep < (int64_t) off.size() && off[(size_t) keep] < keep_bytes) ++keep;
        return std::min(keep, mapped_segs);
    }
    int64_t slots_after(int64_t keep_bytes) const {
        const int64_t k = kept(keep_bytes);
        return k > 0 ? (off[(size_t) k - 1] + size[(size_t) k - 1]) / kBlob : 0;
    }
    int64_t shrink(int64_t keep_bytes) {   // the bytes it frees
        const int64_t before = mapped();
        mapped_segs = kept(keep_bytes);
        return before - mapped();
    }
    CacheTail tail() const {
        return {mapped(), [this](int64_t pos) { return start_below(pos); }, [this](int64_t keep) { return slots_after(keep); }};
    }
};
}  // namespace

int main() {
    using basalt::core::KvFloorPlan;
    using basalt::core::kKvFloorFull;
    {   // the lowest cut: a granule start over the tail, a large segment's start before it, the mapped end when none may go
        const FakeCache c(4, 512 * kMiB, 300);
        const CacheTail t = c.tail();
        const int64_t all = c.slots_after(t.mapped);
        check(lowest_cut(t, all + 1) == t.mapped, "a floor above the slots lets no segment go");
        const int64_t in_tail = lowest_cut(t, all - 100);
        check(in_tail % kG == 0 && in_tail > 4 * 512 * kMiB && c.slots_after(in_tail) >= all - 100 && c.slots_after(in_tail - kG) < all - 100,
              "over the elastic tail the cut is the last granule that leaves the floor");
        const int64_t in_head = lowest_cut(t, (512 * kMiB) / kBlob + 5);
        check(in_head == 2 * 512 * kMiB, "before the tail the cut is a whole segment's start");
        check(lowest_cut(t, 0) == 0, "no floor: everything may go");
        CacheTail none{0, [](int64_t) { return (int64_t) -1; }, [](int64_t) { return (int64_t) 0; }};
        check(lowest_cut(none, 0) == 0 && pool_floor_room(7 * kG, 5 * kG, none, lowest_cut(none, 0)) == 12 * kG, "a cache in one allocation gives nothing");
    }
    {   // the room: the pages out, the free memory (signed) and the tail down to the cut
        const FakeCache c(2, 512 * kMiB, 100);
        const CacheTail t = c.tail();
        const int64_t cut = t.mapped - 60 * kG;
        check(pool_floor_room(10 * kG, 30 * kG, t, cut) == 100 * kG, "pages out + free + tail");
        check(pool_floor_room(10 * kG, -20 * kG, t, cut) == 50 * kG, "a card short of its reserve gives that much less");
        check(pool_floor_room(10 * kG, -90 * kG, t, cut) == 10 * kG, "never less than the pages out");
        // the cut for a lack
        check(pool_floor_cut(t, 25 * kG, 30 * kG) == t.mapped, "the free memory covers the lack: no cut");
        check(pool_floor_cut(t, 0, -5 * kG) == t.mapped, "nothing lacks: no cut, whatever the card has free");
        check(pool_floor_cut(t, 40 * kG, 30 * kG) == t.mapped - 10 * kG, "the rest comes off the tail, in granules");
        check(pool_floor_cut(t, 40 * kG - 1, 30 * kG) == t.mapped - 10 * kG, "a part of a granule takes the granule");
        check(pool_floor_cut(t, 10 * kG, -5 * kG) == t.mapped - 15 * kG, "a card short of its reserve gives it back too");
        check(pool_floor_cut(t, 130 * kG + 1, 30 * kG) == 512 * kMiB, "past the tail a whole large segment goes");
        check(pool_floor_cut(t, t.mapped + 31 * kG, 30 * kG) == -1, "a lack past the cache has no cut");
    }
    {   // a floor that takes the whole room is cut exactly at the lowest cut from the room it was counted against; the same
        // lack against a byte less of free memory cuts a granule below it, under the cache's floor, so the cut comes from
        // the reading the count came from
        FakeCache c(4, 512 * kMiB, 300);
        const CacheTail t = c.tail();
        const int64_t cache_floor = c.slots_after(t.mapped) - 100, free_room = 700 * kMiB;
        const int64_t low = lowest_cut(t, cache_floor);
        const int64_t lack = (int64_t) pool_floor_room(0, free_room, t, low);
        const int64_t cut = pool_floor_cut(t, lack, free_room);
        check(cut == low && c.slots_after(cut) >= cache_floor, "the whole room's cut is the lowest cut");
        const int64_t drifted = pool_floor_cut(t, lack, free_room - 1);
        check(drifted == low - kG && c.slots_after(drifted) < cache_floor, "a byte less free cuts below the cache's floor");
        check(c.shrink(cut) == t.mapped - low && free_room + (t.mapped - low) == lack, "the planned cut frees the lack exactly");
    }
    // a floor's count against the room, as the engine sizes it: for free memory from short to ample and caches whose floor
    // falls in the tail or before it, the count the refusal names has a cut that leaves the floor's slots and frees its pages,
    // and one token more does not fit
    const auto conv = [](int64_t p) { return (uint64_t) ((p * 10560 + kG - 1) / kG * kG); };          // a pool slot's cells
    const auto first = [](int64_t p) { return (uint64_t) ((std::max<int64_t>(p, 4096) * 10800 + kG - 1) / kG * kG + 24 * kG); };   // slot 0: base cells, a draft store
    for (const int64_t cache_floor : {314, 3000, 9000})
        for (const int64_t free_room : {-300 * kMiB, (int64_t) 0, 700 * kMiB, 9000 * kMiB}) {
            FakeCache c(14, 1024 * kMiB, 1200);
            const KvFloorPlan plan{4, 1048576, conv, first};
            const uint64_t out = first(0);   // slot 0's base cells are backed
            const CacheTail t = c.tail();
            const uint64_t room = pool_floor_room(out, free_room, t, lowest_cut(t, cache_floor));
            check(plan.bytes(kKvFloorFull) > room, "the whole pool does not fit this card");
            const int64_t n = plan.fit(room);
            check(n > 0 && plan.bytes(n) <= room && plan.bytes(n + 1) > room, "the count named fits and one more does not");
            const int64_t lack = (int64_t) (plan.bytes(n) - out);
            const int64_t cut = pool_floor_cut(t, lack, free_room);
            check(cut >= 0 && c.slots_after(cut) >= cache_floor, "its cut leaves the cache its floor");
            const int64_t freed = cut < t.mapped ? c.shrink(cut) : 0;
            check(freed == t.mapped - cut && free_room + freed >= lack, "and frees its pages above the reserve");
            const std::vector<basalt::core::KvFloorCard> card{{"m", plan, room}};
            check(basalt::core::kv_floor_refusal(n, card).empty() && !basalt::core::kv_floor_refusal(n + 1, card).empty(),
                  "the count starts, the next is refused");
        }
    // the pool's headroom for the batch windows' graphs: only beside slots that run batch kernels
    check(pool_graph_headroom(true, true) == kGraphHeadroom && pool_graph_headroom(false, true) == 0 && pool_graph_headroom(true, false) == 0,
          "the graph headroom stands beside batch slots alone");
    // single-slot trim keeps the startup elastic floor on slot 0 while multi-slot pools release idle slots to 0
    check(trim_keep_cells(0, 0, 0, 32768, 64, 16384) == 32768 &&
              trim_keep_cells(1, 0, 0, 4096, 64, 4096) == 4096 &&
              trim_keep_cells(1, 0, 200, 4096, 280, 4096) == 4096 &&
              trim_keep_cells(1, 0, 40000, 4096, 40080, 4096) == 40080 &&
              trim_keep_cells(2, 0, 0, 4096, 64, 4096) == 0 &&
              trim_keep_cells(2, 1, 0, 4096, 64, 4096) == 0 &&
              trim_keep_cells(2, 0, 200, 4096, 280, 4096) == 280,
          "trim_keep_cells retains startup floor on lone slot 0 and releases multi-slot idle slots to 0");
    // graph_room_side preserves split chain B whenever shrinking the cache stays at or above the floor,
    // falls back to pipe_give_back only when shrinking would breach the floor, and never lets chain B release itself.
    check(!graph_room_needs_pipe_give_back(4678, 1024, true), "cache shrink above floor keeps split chain B");
    check(!graph_room_needs_pipe_give_back(1024, 1024, true), "cache shrink at exact floor keeps split chain B");
    check(graph_room_needs_pipe_give_back(1023, 1024, true), "cache shrink below floor triggers last-resort chain B give-back");
    check(!graph_room_needs_pipe_give_back(0, 1024, false), "chain B itself never calls pipe_give_back");

    if (fails == 0) std::printf("pool_floor_room_test: ok\n");
    return fails == 0 ? 0 : 1;
}
