// src/models/mistral5/tier_reclaim.hpp - Pure host handling for a temporary expert-copy reclaim result.
#pragma once

#include <string>

namespace basalt::models::mistral5 {

/// Apply a tier reclaim result: a real failure is propagated through `err` and returns false; a no-room
/// shortfall is reported to `warn` and tolerated so the caller can still grow and rebuild its tables.
template <class ReclaimFn, class WarnFn>
inline bool reclaim_tier_or_warn(ReclaimFn&& reclaim, WarnFn&& warn, std::string& err) {
    std::string reason;
    bool no_room = false;
    if (!reclaim(reason, no_room)) {
        if (!no_room) {
            err = reason;
            return false;
        }
        warn(reason);
    }
    return true;
}

}  // namespace basalt::models::mistral5
