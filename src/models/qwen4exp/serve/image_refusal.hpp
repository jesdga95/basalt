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
int image_tokens_for_bytes(uint64_t free_bytes, int min_tokens, int max_tokens, ArenaBytes arena_bytes) {
    int lo = min_tokens, hi = max_tokens;
    if (arena_bytes(lo) > free_bytes) return 0;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (arena_bytes(mid) <= free_bytes) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

/// These are positive dimensions from validated input headers. Keep the two host decodes within one image's limit.
inline bool pair_decode_fits(basalt::vision::Size a, basalt::vision::Size b) {
    return (int64_t) a.w * a.h + (int64_t) b.w * b.h <= basalt::vision::kMaxImagePixels;
}

/// Free bytes plus a command-scoped arena that can be released before growing it, while preserving the reserve.
inline bool pair_arena_fits(size_t free_bytes, size_t held_bytes, size_t need_bytes, size_t reserve_bytes) {
    if (need_bytes > SIZE_MAX - reserve_bytes) return false;
    const size_t required = need_bytes + reserve_bytes;
    return free_bytes >= required || held_bytes >= required - free_bytes;
}

/// Two uploads cost more than serial reuse for small views. In ascending order the serial path can instead pay
/// twice, first for a and again to grow the arena for b. Keep that case eligible when the second view is large.
inline bool pair_worth_staging(int a, int b, int64_t attached, int64_t auxiliary_attached = 0) {
    constexpr int min_tokens = 240;
    const int smaller = std::min(a, b), larger = std::max(a, b);
    if (smaller <= 0 || larger > 8ll * smaller || (attached >= larger && auxiliary_attached < smaller)) return false;
    return smaller >= min_tokens || (a > attached && b > a && b >= min_tokens);
}

/// The canvas limits with an image held to `limit` merged tokens (0: the model's own limit).
inline basalt::vision::Geometry image_geometry(basalt::vision::Geometry geo, int limit) {
    if (limit > 0) geo.max_tokens = std::min(geo.max_tokens, limit);
    return geo;
}

/// Fit to the processor first. Rounding to whole patches can already have brought its canvas within
/// the cache limit. If it is still too large, fit from the source dimensions to avoid rounding twice.
inline basalt::vision::Size cache_image_size(int w, int h, const basalt::vision::Geometry& geo, int limit) {
    const auto normal = basalt::vision::fit_size(w, h, geo);
    const int stride = geo.patch * geo.merge;
    if (limit > 0 && stride > 0 && (normal.w / stride) * (normal.h / stride) > limit)
        return basalt::vision::fit_size(w, h, image_geometry(geo, limit));
    return normal;
}

/// Outcome of pre-attaching the image encoder before a multi-image batch.
enum class ImageAttachStatus { Ok, CapacityRefused, Error };

/// Runs a multi-image batch: pre-attaches once to the largest valid image (`peak_tokens`) when it exceeds the current
/// attachment. A recoverable capacity refusal still lets earlier smaller images run in order before an oversized image
/// reports its own refusal; any non-capacity attach error propagates immediately.
template<class Preattach, class EncodeOne>
bool run_image_batch(size_t count, int64_t peak_tokens, int64_t attached_tokens, Preattach&& preattach,
                     EncodeOne&& encode_one) {
    if (count > 1 && peak_tokens > attached_tokens) {
        if (preattach(peak_tokens) == ImageAttachStatus::Error) return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!encode_one(i)) return false;
    }
    return true;
}

/// Picks the expert-cache loan size once `min_slots` already fits in `usable_slots`: multi-encode commands upgrade to
/// `resident_slots` when it fits without refusing or triggering extra KV giveback, avoiding per-encode weight copies.
inline int64_t image_attach_slots(int64_t min_slots, int64_t resident_slots, int64_t usable_slots,
                                  bool prefer_resident) {
    if (prefer_resident && resident_slots > min_slots && resident_slots <= usable_slots) return resident_slots;
    return min_slots;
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
