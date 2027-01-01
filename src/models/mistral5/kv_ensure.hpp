// src/models/mistral5/kv_ensure.hpp - recovery step selection when elastic KV backing hits a VRAM floor.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

/// The normal reservation owns page crossings. Find the longest prefix covered by every mapped cache.
template<class Growth>
int mapped_lookup_rows(int neural, int verifier, int64_t pos, const Growth& growth) {
    if (growth(pos + verifier) == 0) return verifier;
    int low = neural, high = verifier;
    while (low + 1 < high) {
        const int mid = (low + high) / 2;
        if (growth(pos + mid) == 0) low = mid;
        else high = mid;
    }
    return low;
}

/// Combine two populated pools' kv_pool_fits_after results. A pool already fitting (-1) needs no release.
constexpr int kv_pair_fits_after(int a, int b) {
    if (a == 0 || b == 0) return 0;
    return a == 1 || b == 1 ? 1 : -1;
}

enum class KvEnsureStep {
    Shrink,
    PartialLend,
    LendAll,
    DropPromptRoom,
    Refuse,
};

struct KvEnsureState {
    int attempt = 0;
    bool keep_prompt = true;
    bool lent = false;
    bool shrunk = false;

    bool needs_restore() const { return lent || shrunk; }
};

/// Bytes of mapped extension slots the prompt path can shrink before allocating.
inline uint64_t kv_ensure_shrinkable_ext(bool frozen, bool can_partial_lend, int64_t mapped_ext) {
    return !frozen && !can_partial_lend && mapped_ext > 0 ? (uint64_t) mapped_ext : 0;
}

/// Prompt staging gives up temporary decode copies and shrinkable extension slots before allocating.
/// Count that reclaimable space toward the soft prompt reserve, never toward the card's free-memory floor.
inline uint64_t kv_ensure_keep_free(uint64_t free_floor, uint64_t prompt_room, const KvEnsureState& st,
                                    uint64_t copies = 0, uint64_t ext_bytes = 0) {
    if (!st.keep_prompt) return free_floor;
    const uint64_t rem = prompt_room > copies ? prompt_room - copies : 0;
    return free_floor + (rem > ext_bytes ? rem - ext_bytes : 0);
}

/// Next recovery step after KV backing failed for device room (not a full KV pool, and the KV pool is usable).
/// Preserves the soft prompt reserve while borrowable copies can still be shrunk or lent, then drops it down to
/// `free_floor` rather than refusing the conversation (PromptPath::begin degrades to narrower chunks or decode windows).
inline KvEnsureStep kv_ensure_next_step(const KvEnsureState& st, bool frozen, bool has_homes, bool can_partial_lend,
                                        uint64_t prompt_room) {
    if (!frozen) {
        if (st.attempt == 0) return KvEnsureStep::Shrink;
        if (!has_homes) {
            if (st.attempt == 1 && can_partial_lend) return KvEnsureStep::PartialLend;
            if (st.attempt <= 2) return KvEnsureStep::LendAll;
        }
    }
    if (st.keep_prompt && prompt_room > 0) return KvEnsureStep::DropPromptRoom;
    return KvEnsureStep::Refuse;
}

}  // namespace basalt::models::mistral5
