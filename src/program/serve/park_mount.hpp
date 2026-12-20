// src/program/serve/park_mount.hpp - whether a parked image can be mounted on this runtime.
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/model/adapter.hpp"

#include <cstddef>
#include <optional>
#include <utility>

namespace basalt::program::serve {

/// A refused probe cannot measure the layout. A successful probe can legitimately report zero bytes.
inline bool parked_state_sized(std::size_t saved, model::Status status, std::size_t want) {
    return status == model::Status::Refused || (status == model::Status::Ok && saved == want);
}

/// The caller must fall back to a fresh read even if the cache cannot take the image back.
inline void repark_refused(core::ConversationCache& cache, std::optional<core::SavedConversation>& incoming,
                           std::size_t slots) {
    if (incoming->from_slot) cache.put_slot(std::move(*incoming), slots);
    else (void) cache.put(std::move(*incoming));
    incoming.reset();
}

}  // namespace basalt::program::serve
