// src/models/mistral5/kv_ensure.hpp - recovery step selection when elastic KV backing hits a VRAM floor.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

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

/// Free-memory floor for the current KV backing attempt.
inline uint64_t kv_ensure_keep_free(uint64_t free_floor, uint64_t prompt_room, const KvEnsureState& st) {
    return free_floor + (st.keep_prompt ? prompt_room : 0);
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
