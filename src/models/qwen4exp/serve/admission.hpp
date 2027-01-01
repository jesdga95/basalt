// src/models/qwen4exp/serve/admission.hpp - how far a request's KV may take the expert cache down.
//
// The cache never goes below the slots a 256-token prompt chunk needs, so any prompt can be read.  A read admitted
// beside other slots' cells that leaves the cache only that floor reads in chunks of 256 tokens on CUDA0 alone (the
// layer split reads chunks of kSplitMinChunk and more), several times slower, while the slots beside it starve behind
// it; those slots end and give their cells back, so the read waits for room instead.  Nothing here reads engine state.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

/// The smallest chunk the prompt split reads across the cards: a part whose chunk is below it is read on CUDA0 alone.
constexpr int64_t kSplitMinChunk = 4096;

/// The slots the cache keeps for a fit that backs `new_cells` more cells of KV beside `peers` other slots that hold cells.
/// `floor`: the cache's floor for any prompt; `split_floor`: the slots of a chunk of kSplitMinChunk (0 without a layer
/// split); `read_cells`: the new cells from which the fit is a read's (a window's grow backs a few more than its slot holds).
inline int64_t admission_floor_slots(int64_t floor, int64_t split_floor, int64_t new_cells, int64_t read_cells, int peers) {
    return peers > 0 && new_cells >= read_cells ? std::max(floor, split_floor) : floor;
}

/// Whether backing a cold prompt's KV beside unripe idle slots would degrade the prompt enough to park idle
/// conversations ahead of the read instead of waiting for their idle grace.
/// Triggers when (1) a chunked read would run in a narrower chunk than with idle KV freed, (2) the grow would
/// push the expert cache below its admission floor, or (3) a large cold read (>= `read_cells`) would cut the
/// live expert cache by more than half while freeing idle KV recovers slots.
inline bool prompt_preempt_needed(int64_t prompt_tokens, int64_t short_read, int64_t read_cells,
                                  int64_t add_bytes, int64_t room_bytes, int64_t live_slots,
                                  int64_t slots_after, int64_t slots_best, int64_t floor_slots,
                                  int64_t want_chunk, int64_t chunk_after) {
    if (prompt_tokens <= 0) return false;
    if (prompt_tokens > short_read && want_chunk > 0 && chunk_after < want_chunk) return true;
    const int64_t free_room = std::max<int64_t>(0, room_bytes);
    if (add_bytes > free_room) {
        if (floor_slots > 0 && slots_after < floor_slots) return true;
        if (prompt_tokens >= read_cells && live_slots > 0 && slots_best > slots_after && slots_after * 2 < live_slots)
            return true;
    }
    return false;
}

}  // namespace basalt::models::qwen4exp::serve
