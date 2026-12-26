// src/models/mistral5/kv_ensure.hpp - recovery step selection when elastic KV backing hits a VRAM floor.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

/// Combine two populated pools' kv_pool_fits_after results. A pool already fitting (-1) needs no release.
constexpr int kv_pair_fits_after(int a, int b) {
    if (a == 0 || b == 0) return 0;
    return a == 1 || b == 1 ? 1 : -1;
}

// The first back charges the slot's graphs to the pool, but only pages come from the reservoir or the driver.
constexpr uint64_t kv_page_growth(uint64_t pool_growth, uint64_t unmapped, bool already_backed) {
    return already_backed ? pool_growth : pool_growth - unmapped;
}

constexpr uint64_t kv_fresh_bytes(uint64_t pages, uint64_t held) {
    return pages > held ? pages - held : 0;
}

// Only pages not already paid for need a fresh reading of the pinned RAM budget.
inline bool kv_host_satisfied(uint64_t growth, uint64_t held, uint64_t (*budget)(bool*, bool)) {
    const uint64_t fresh = kv_fresh_bytes(growth, held);
    if (!fresh) return true;
    bool known = false;
    return fresh <= budget(&known, true) || !known;
}

struct KvDeviceRoom {
    uint64_t grow;
    uint64_t released;
    bool can_yield;
};

// Trimming idle slots releases pages above the floor to the driver. The rest can serve KV, never experts.
constexpr KvDeviceRoom kv_device_room(uint64_t pages, uint64_t idle_pages,
                                      uint64_t held_free, uint64_t owned, uint64_t floor) {
    const uint64_t excess = owned > floor ? owned - floor : 0;
    const uint64_t released = floor == 0 || idle_pages < excess ? idle_pages : excess;
    const uint64_t grow = kv_fresh_bytes(pages, held_free + (idle_pages - released));
    // Once idle slots cover all the excess, parking a conversation can only help new KV growth.
    return {grow, released, grow > 0 || floor == 0 || excess > released};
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
