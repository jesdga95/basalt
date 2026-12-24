// src/program/serve/park_checkpoints.hpp - moving the outgoing checkpoints to the RAM tier.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace basalt::program::serve {

// On a miss between two short, independent questions prefer the expensive document already parked.
// Only replacement changes. Returning to the document still requires an exact prefix match.
inline bool keep_parked_document(core::ConversationCache& cache, const std::vector<int32_t>& prompt,
                                 const std::vector<int32_t>& live, const std::vector<core::ConversationCheckpoint>& checks,
                                 int64_t marker, uint64_t adapter) {
    if (marker < 0 || prompt.size() > 8192 || live.size() > 8192 || checks.size() > 1 ||
        (!checks.empty() && checks.front().source != core::ConversationCheckpoint::kTurnEnd)) return false;
    const auto first = std::find(prompt.begin(), prompt.end(), marker);
    if (first == prompt.end() || first - prompt.begin() >= 256) return false;
    const auto prefix = first + 1 - prompt.begin();
    const auto one_turn = [&](const auto& ids) {
        return (int64_t) ids.size() > prefix && std::equal(prompt.begin(), first + 1, ids.begin()) &&
               std::find(ids.begin() + prefix, ids.end(), marker) == ids.end();
    };
    if (!one_turn(prompt) || !one_turn(live)) return false;
    const size_t minimum = std::max<size_t>(65536, 16 * std::max(prompt.size(), live.size()));
    return cache.defer_untiered_park(3, [&](const core::SavedConversation& image) {
        const size_t n = image.live.ids.size();
        if (image.adapter != adapter || !image.live.imgs.empty() || !image.stage_images.empty() ||
            n < minimum || !one_turn(image.live.ids)) return false;
        for (const auto& c : image.checkpoints)
            if (c.source == core::ConversationCheckpoint::kTurnEnd && c.imgs.empty() &&
                c.ids.size() >= minimum && c.ids.size() <= n && n - c.ids.size() <= 4096) return true;
        return false;
    });
}

// Only a full switch abandons the outgoing chain. A tightly sized text
// checkpoint has the same cache charge after a move as after a fresh copy.
inline bool can_handoff_checkpoints(const std::vector<core::ConversationCheckpoint>& checks, int64_t kept) {
    if (kept != 0 || checks.empty()) return false;
    for (const auto& c : checks) {
        if (c.ids.empty() || c.state_a.empty() ||
            c.bytes() != c.ids.size() * sizeof(int32_t) + c.state_a.size()) return false;
    }
    return true;
}

// A handoff keeps the payload in the cache budget. Only the destination
// vector's entries need fresh RAM, since the live buffers already exist.
struct ParkCheckpointBytes {
    size_t image;
    size_t allocation;
};

inline ParkCheckpointBytes park_checkpoint_bytes(const std::vector<core::ConversationCheckpoint>& checks, bool handoff) {
    size_t payload = 0;
    for (const auto& c : checks) payload += c.bytes();
    if (!handoff) return {payload, payload};
    const size_t entries = checks.size() * sizeof(core::ConversationCheckpoint);
    return {entries + payload, entries};
}

// Move the settled buffers in order. The live vector may have spare capacity
// that would push an otherwise identical park over its byte budget.
inline void handoff_checkpoints(std::vector<core::ConversationCheckpoint>& from,
                                std::vector<core::ConversationCheckpoint>& to) {
    to.resize(from.size());
    std::move(from.begin(), from.end(), to.begin());
    from.clear();
}

// ConversationCache::put consumes its image only on success.
inline bool put_ram_image(core::ConversationCache& cache, core::SavedConversation&& image, size_t held,
                          std::vector<core::ConversationCheckpoint>* give, size_t& bytes) {
    if (give) handoff_checkpoints(*give, image.checkpoints);
    bytes = image.bytes();
    if (cache.put(std::move(image), held)) return true;
    if (give) handoff_checkpoints(image.checkpoints, *give);
    return false;
}

}  // namespace basalt::program::serve
