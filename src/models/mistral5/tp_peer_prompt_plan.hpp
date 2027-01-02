// src/models/mistral5/tp_peer_prompt_plan.hpp - Pure host helpers for TpPeerPrompt capacity reuse and ownership.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::models::mistral5 {

/// Returns true iff expert (l, e) should be owned by a peer card during TpPeerPrompt prefill:
/// it must NOT be resident on Rank 0 or Rank 1 (guards shadow-cached experts when restored locally)
/// and must have a resident copy on a peer card.
inline bool tp_peer_prompt_owns(bool resident_r0, bool resident_r1, bool has_peer_copy) noexcept {
    return !resident_r0 && !resident_r1 && has_peer_copy;
}

/// Models TpPeerPrompt's retained peer buffer capacity (`peer_cap_rows_`) across `begin()` / `end()` turns.
struct TpPeerCapState {
    int cap_rows = 0;
    int active_rows = 0;
    uint64_t live_bytes = 0;
    uint64_t peak_bytes = 0;
    int alloc_count = 0;
    int free_count = 0;

    /// Ensures retained peer capacity covers `need_rows` (reusing existing buffers when `cap_rows >= need_rows`,
    /// or freeing the old slab before growing once to `need_rows`).
    void begin(int need_rows, uint64_t bytes_per_row) {
        if (need_rows <= 0) { active_rows = 0; return; }
        if (need_rows > cap_rows) {
            if (cap_rows > 0) {
                ++free_count;
                live_bytes = 0;
            }
            cap_rows = need_rows;
            live_bytes = (uint64_t) cap_rows * bytes_per_row;
            peak_bytes = std::max(peak_bytes, live_bytes);
            ++alloc_count;
        }
        active_rows = need_rows;
    }

    /// Ends a prompt read while retaining `cap_rows` for subsequent turns (zeroing active row count).
    void end() { active_rows = 0; }

    /// Releases all retained buffers on shutdown or shrink.
    void release_all() {
        if (cap_rows > 0) ++free_count;
        cap_rows = 0;
        active_rows = 0;
        live_bytes = 0;
    }
};

}  // namespace basalt::models::mistral5
