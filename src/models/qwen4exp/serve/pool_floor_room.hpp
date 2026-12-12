// src/models/qwen4exp/serve/pool_floor_room.hpp - the room of a KV floor (--kv-pool full|N) on one card of the elastic KV,
// and the cut of the expert cache that makes it.
//
// A floor's pages are device memory a conversation's grow would take: the card's free memory above the reserve and the
// window graphs' headroom, then the expert cache's tail. A shrink gives the tail back in whole segments (granules over
// the elastic tail, larger ones before it), so the room counts whole segments only: every count of tokens that fits the
// room has a cut that frees its pages, which is what lets the count a refusal names start. Nothing here reads engine state.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>

namespace basalt::models::qwen4exp::serve {

/// The expert cache as a shrink sees it (core::ExpertCache's own figures): `mapped` bytes backed now, `start_below(pos)` the
/// largest start of a mapped segment below `pos` (-1: none), `slots_after(keep)` the slots a shrink to `keep` bytes leaves.
struct CacheTail {
    int64_t mapped = 0;
    std::function<int64_t(int64_t)> start_below, slots_after;
};

/// The lowest start of a mapped segment a shrink may cut at with `floor` slots left; `mapped` when no segment may go.
inline int64_t lowest_cut(const CacheTail& c, int64_t floor) {
    int64_t cut = c.mapped;
    for (int64_t s = c.start_below(cut); s >= 0 && c.slots_after(s) >= floor; s = c.start_below(cut)) cut = s;
    return cut;
}

/// The room of a floor: the pages the card's sessions hold already (`out`), and what the card gives beyond them, its free
/// memory above the reserve and the headroom (`free_room`, signed: a card short of them gives that much less) and the cache
/// down to `cut` (lowest_cut).
inline uint64_t pool_floor_room(uint64_t out, int64_t free_room, const CacheTail& c, int64_t cut) {
    return out + (uint64_t) std::max<int64_t>(0, free_room + (c.mapped - cut));
}

/// Where the cache is cut so `lack` more bytes are free above the reserve and the headroom: the highest start of a mapped
/// segment that frees them, `mapped` when the free memory covers them, -1 when no cut does (a lack past the room).
inline int64_t pool_floor_cut(const CacheTail& c, int64_t lack, int64_t free_room) {
    if (lack <= std::max<int64_t>(0, free_room)) return c.mapped;
    return c.start_below(c.mapped - (lack - free_room) + 1);
}

}  // namespace basalt::models::qwen4exp::serve
