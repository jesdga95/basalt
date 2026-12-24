// src/models/qwen4exp/serve/image_refusal.hpp - the room for an image in free VRAM or in lent expert-cache slots.
#pragma once

#include "basalt/vision/preprocess.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

namespace basalt::models::qwen4exp::serve {

/// The encoder's arena grows with merged tokens, including its weights and aligned work buffers.
/// Zero means even the smallest image is over budget.
template<class ArenaBytes>
int tensor_image_tokens(uint64_t free_bytes, int min_tokens, int max_tokens, ArenaBytes arena_bytes) {
    int lo = min_tokens, hi = max_tokens;
    if (arena_bytes(lo) > free_bytes) return 0;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (arena_bytes(mid) <= free_bytes) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

/// The canvas limits with an image held to `limit` merged tokens (0: the model's own limit).
inline basalt::vision::Geometry image_geometry(basalt::vision::Geometry geo, int limit) {
    if (limit > 0) geo.max_tokens = std::min(geo.max_tokens, limit);
    return geo;
}

/// Why an image of `need` encoder bytes, `k` slots by `cache_slots_for`, does not fit the `room` slots that can be
/// lent from a cache of `live_slots` live slots (`live_bytes`).  `cache_slots_for` answers one past the live count
/// for bytes the live slots cannot hold at all, so that count is no slot figure: the line names the bytes then.
inline std::string image_lend_refusal(int64_t k, int64_t room, uint64_t need, int64_t live_slots, int64_t live_bytes) {
    char buf[256];
    if (k > live_slots)
        std::snprintf(buf, sizeof buf,
                      "the image needs %.2f GiB of expert-cache slots and the cache's %lld live slots hold %.2f GiB "
                      "(%lld of them can be lent)",
                      (double) need / 1073741824.0, (long long) live_slots, (double) live_bytes / 1073741824.0,
                      (long long) room);
    else
        std::snprintf(buf, sizeof buf, "the image needs %lld expert-cache slots (%.2f GiB) and %lld can be lent",
                      (long long) k, (double) need / 1073741824.0, (long long) room);
    return buf;
}

}  // namespace basalt::models::qwen4exp::serve
