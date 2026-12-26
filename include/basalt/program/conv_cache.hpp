// include/basalt/program/conv_cache.hpp - the conversation cache's retention policy: which checkpoint
// leaves when the cache is over its slot budget.
//
// The cache holds conversation checkpoints: snapshots of the running state (the GDN recurrence, the PLE
// history, the QSA indexer tails - `ConvCheckpoint` in src/program/serve/state.hpp) that a request resumes its prompt
// from instead of reading those tokens again.  The request path keeps only the checkpoints whose tokens
// are a prefix of the current prompt - any other checkpoint's positional cells have been overwritten,
// because the KV cache is one arena that holds one branch of history at a time - so at any moment the
// retained checkpoints are a CHAIN: sorted by length, each a prefix of the next.  That is a radix cache's
// tree collapsed onto the one branch of history the session can hold.
//
// The chain's root is therefore the deepest point every request so far has shared - in practice the end
// of the system prompt, which every new chat of the same client mounts through - and it is exactly the
// node a radix cache keeps alive while its leaves rotate.  First-in-first-out kept it only by accident of
// being first: after `prompt_cache` newer checkpoints it was gone, and the next chat read the whole
// prefix again at prefill speed.  So:
//
//   * the root is PINNED: dropping it frees one slot's ~118 MB and costs every future conversation that
//     shares the prefix a full re-read of it;
//   * every other slot rotates by least recent use.  A checkpoint's stamp advances when it is created,
//     when a new checkpoint lands on its length, and when a request mounts through it.
//
// With a budget below two slots there is no room to keep root and leaf apart, so the pin switches off and
// the oldest checkpoint leaves - the previous behaviour, one slot = the newest point only.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::program::conv_cache {

/// The index in `stamps` of the chain item to drop once the chain holds more than `cap` items.  `stamps`
/// are the items' last-use stamps; the caller owns the chain and erases the returned index.  Pure and
/// deterministic so conv_cache_test.cpp can walk the scenarios by hand.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap, size_t root = 0, size_t anchor = SIZE_MAX) {
    if (cap < 2 || n < 2) return 0;   // no room for root and leaf: the pin is off, the oldest leaves
    size_t v = n;
    for (size_t i = 0; i < n; ++i)
        if (i != root && (cap < 3 || i != anchor) && (v == n || stamps[i] < stamps[v])) v = i;
    if (v == n) return root < n ? root : 0;
    return v;
}

/// The checkpoints a batch slot keeps between its requests: its shortest (the system prompt, which other chats share)
/// and its latest turn ends.  At least kSlotCheckpoints, so a client's side request between two turns leaves the turn
/// before it, and up to `prompt_cache` when `--prompt-cache` is larger so a client that shortens older messages keeps
/// earlier turn ends to resume from.
constexpr size_t kSlotCheckpoints = 3;

inline size_t slot_checkpoints(int64_t prompt_cache) {
    return prompt_cache > (int64_t) kSlotCheckpoints ? (size_t) prompt_cache : kSlotCheckpoints;
}

/// The checkpoints inside long prompt parts (ConversationCheckpoint::kPeriodic) a chain keeps beside those, its deepest.
/// They take only what the pool's other checkpoints leave (pool_most does not count them) and are the first to go.
constexpr size_t kStrides = 4;

/// The most checkpoints the pool reserves for the chains together.  `slots` 0: the solo chain alone, `prompt_cache`.
/// One slot: the solo chain and slot 0's kSlotCheckpoints (slot 0 is the solo session: no request sets the solo chain
/// aside).  More slots: `prompt_cache` in the solo chain and in the chain of a request working in another slot, and
/// kSlotCheckpoints in every slot.  Individual slots may still retain up to slot_checkpoints(prompt_cache) when the
/// pool has spare capacity.
inline size_t pool_most(int64_t prompt_cache, int64_t slots) {
    if (prompt_cache <= 0) return 0;
    if (slots <= 0) return (size_t) prompt_cache;
    if (slots == 1) return (size_t) prompt_cache + kSlotCheckpoints;
    return (size_t) (2 * (uint64_t) prompt_cache + kSlotCheckpoints * (uint64_t) slots);
}
/// The checkpoints every chain of a server holds together (the solo session's and every batch slot's) under a pool of
/// `pool_bytes`: as many as it fits past the one a save fills before the least recently used leaves, and no more than
/// the chains can hold (pool_most).  A checkpoint with no bytes takes nothing from the pool.  0: the pool fits fewer
/// than two.
inline size_t pool_checkpoints(uint64_t pool_bytes, uint64_t checkpoint_bytes, int64_t prompt_cache, int64_t slots) {
    if (prompt_cache <= 0) return 0;
    const uint64_t most = pool_most(prompt_cache, slots);
    if (checkpoint_bytes == 0) return (size_t) most;
    const uint64_t fit = pool_bytes / checkpoint_bytes;
    return fit < 2 ? 0 : (size_t) std::min(fit - 1, most);
}

/// One root per slot can fill the reserved pool, leaving no room for a later turn.
inline bool pool_only_fits_roots(size_t pool, int64_t slots) {
    return pool >= 2 && slots > 1 && pool <= (size_t) slots;
}

/// The checkpoint to drop once the chains hold more than the pool: `chains[c]` are chain c's stamps, its root first.
/// Evict the least recently used non-root before roots. If that would immediately discard the turn just
/// saved, prefer an older idle slot's lone root. {chains.size(), 0} when every chain is empty.
inline std::pair<size_t, size_t> pool_victim(const std::vector<std::vector<uint64_t>>& chains,
                                           const std::vector<size_t>& roots = {},
                                           const std::vector<bool>& idle = {}, uint64_t saved_turn = 0) {
    size_t vc = chains.size(), vi = 0;
    bool v_root = true;
    for (size_t c = 0; c < chains.size(); ++c)
        for (size_t i = 0; i < chains[c].size(); ++i) {
            const bool root = i == (c < roots.size() ? roots[c] : 0);
            if (vc == chains.size() || (v_root && !root) || (v_root == root && chains[c][i] < chains[vc][vi])) {
                vc = c;
                vi = i;
                v_root = root;
            }
        }
    if (saved_turn && !v_root && chains[vc][vi] == saved_turn) {
        for (size_t c = 0; c < chains.size() && c < idle.size(); ++c)
            if (idle[c] && chains[c].size() == 1 && chains[c][0] < chains[vc][vi]) {
                vc = c;
                vi = 0;
            }
    }
    return {vc, vi};
}

}  // namespace basalt::program::conv_cache
