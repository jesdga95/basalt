#pragma once
// The host bytes a server page-locks after the expert cache is sized.  Locked host memory takes device memory for its
// mapping, so the cache's estimate charges these bytes at the rate a probe measures.

#include "basalt/core/exact_slots.hpp"
#include "basalt/program/conv_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::models::qwen4exp::generate {

/// The most of the cache a prompt chunk borrows (when its copies run from locked RAM).
inline constexpr int64_t kMaxLendPct = 90;

/// The checkpoint pool a server reserves: `pool` checkpoints of `checkpoint_bytes` (every session's part together) under
/// the pool limit and the chains' demand, `keep` blocks of each session's part (the one a save fills besides), and the
/// locked bytes of them all.  pool 0: the limit fits fewer than two checkpoints.
struct CheckpointBlocks {
    size_t pool = 0;
    size_t keep = 0;
    uint64_t pinned = 0;
};
inline CheckpointBlocks checkpoint_blocks(uint64_t checkpoint_bytes, const std::vector<uint64_t>& parts, uint64_t limit,
                                          int64_t prompt_cache, int64_t slots) {
    CheckpointBlocks b;
    b.pool = basalt::program::conv_cache::pool_checkpoints(limit, checkpoint_bytes, prompt_cache, slots);
    if (b.pool == 0) return b;
    b.keep = b.pool + 1;
    for (uint64_t p : parts) b.pinned += p * (uint64_t) b.keep;
    return b;
}

/// What a start knows when it sizes the cache, for the bytes it will lock after.
struct PinFacts {
    // the resident RAM copy of the experts (--resident-experts), and whether its pages are locked
    bool experts_in_ram = false;
    bool pin = false;
    uint64_t expert_bytes = 0;     // every expert
    uint64_t cache_room = 0;       // the VRAM the cache may take
    std::vector<int64_t> profile_blobs;   // the profile's experts' bytes, hottest first: what a start fills the tiers with
    bool prompt_lends = false;     // the prompt path borrows cache slots
    uint64_t kv_tail_bytes = 0;    // the KV's part of the elastic tail: the sessions' unbacked KV
    bool peer_exclusive = false;   // experts the peer holds have no RAM copy (--peer-exclusive)
    uint64_t peer_room = 0;        // what the peer's expert tier may hold
    uint64_t resident_budget = 0;  // --resident-budget-gib (0: none)
    bool ram_known = false;
    uint64_t pinnable = 0;         // the RAM that can be locked
    uint64_t ram_reserve = 0;      // the RAM the tiers leave free
    uint64_t checkpoints = 0;      // the checkpoint pool's locked bytes (checkpoint_blocks), reserved before the copy
};

struct PinBytes {
    uint64_t experts = 0, checkpoints = 0;
    uint64_t total() const { return experts + checkpoints; }
};

/// The bytes of the leading `blobs[from..]` that fill `room` in profile order (each at its slot stride), and where the
/// next tier's fill starts.
inline uint64_t ranked_fill(const std::vector<int64_t>& blobs, size_t& from, uint64_t room) {
    const std::vector<int64_t> rest(blobs.begin() + (std::ptrdiff_t) std::min(from, blobs.size()), blobs.end());
    const int64_t n = basalt::core::blobs_within(rest, room);
    uint64_t bytes = 0;
    for (int64_t i = 0; i < n; ++i) bytes += (uint64_t) rest[(size_t) i];
    from += (size_t) n;
    return bytes;
}

/// The RAM copy's locked bytes are the experts no GPU tier holds at the start (the profile's hottest, as far as each
/// tier's room goes; none without a profile), plus those of the held experts the prompt path and the elastic KV may take
/// back, within the RAM the copy may take after the checkpoint pool; 0 when the experts stay in the file or the copy is
/// not locked.  The checkpoint pool is locked whatever the experts do.
inline PinBytes pinned_after_cache(const PinFacts& f) {
    PinBytes b;
    b.checkpoints = f.checkpoints;
    if (!f.experts_in_ram || !f.pin) return b;
    auto less = [](uint64_t a, uint64_t c) { return a > c ? a - c : 0; };
    size_t next = 0;
    const uint64_t held = ranked_fill(f.profile_blobs, next, f.cache_room);
    const uint64_t peer = f.peer_exclusive ? ranked_fill(f.profile_blobs, next, f.peer_room) : 0;
    const uint64_t outside = less(f.expert_bytes, held + peer);
    const uint64_t lent = std::min(held, (f.prompt_lends ? held * (uint64_t) kMaxLendPct / 100 : 0) + f.kv_tail_bytes);
    const uint64_t ram = f.resident_budget > 0 ? f.resident_budget
                       : f.ram_known         ? less(f.pinnable, f.ram_reserve + f.checkpoints)
                                             : f.expert_bytes;
    b.experts = std::min(outside + lent, ram);
    return b;
}

}  // namespace basalt::models::qwen4exp::generate
