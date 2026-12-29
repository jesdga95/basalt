#pragma once

#include <cstdint>

namespace basalt::program::serve {

enum class ParkRoute { Image, Stream };

/// --conversation-cache-park-mode, in the terms the routing chooses between (CommonOptions' own enum maps onto it).
enum class ParkModeRoute { Auto, Stream, Image };

/// Which route a park asks for first.
///   can_stream: this model's KV can be written from the session a piece at a time (`streams_cells`);
///   tier_refuses: the image tier the park is bound for refuses this size: the RAM cache, or, for a park the RAM
///     tier does not hold, the writer's queue (a whole image over that cap is dropped and never reaches disk,
///     while a write from the session never pays it);
///   ram_admits: RAM admits a whole image of it, the guard floor and any park already in flight apart.
/// `image` never streams.  `stream` streams wherever it can, whatever RAM could have held.  `auto` streams only
/// where the park was never going to stay in RAM: a tier that refuses a park that size, or an image RAM cannot
/// admit.  A model that copies its cells has no stream to ask for, so it always takes the image.
constexpr ParkRoute park_route(ParkModeRoute mode, bool can_stream, bool tier_refuses, bool ram_admits) {
    if (!can_stream || mode == ParkModeRoute::Image) return ParkRoute::Image;
    if (mode == ParkModeRoute::Stream) return ParkRoute::Stream;
    return (tier_refuses || !ram_admits) ? ParkRoute::Stream : ParkRoute::Image;
}

/// Whether a stream that did not store the park leaves it to the route that was not chosen.  True only when the
/// stream was refused before it began - a write from a session already going on, the disk tier's own byte check, or
/// RAM for the write's buffers - so nothing was written and no admission spent.  A write that started and then
/// failed has spent both, and asking the other route for it would pay for a second failure to park.
constexpr bool park_asks_other_route(bool stored, bool refused_before) {
    return !stored && refused_before;
}

/// Whether an idle slot's park asks the disk stream before the RAM tier: only when the mode prefers streaming
/// and the disk tier can actually stream this conversation.
/// On an integrated card a RAM image consumes the same memory the idle slot needs to give back.
constexpr bool idle_slot_prefers_stream(ParkModeRoute mode, bool disk_can_stream, bool integrated = false) {
    return disk_can_stream && (mode == ParkModeRoute::Stream || (mode == ParkModeRoute::Auto && integrated));
}

/// Whether an idle slot whose stream attempt did not store the park asks the RAM tier next. True only when the
/// slot skipped RAM to try the stream first and the stream was refused before it began; if RAM was already asked
/// before the stream, it is not asked a second time.
constexpr bool idle_slot_asks_ram_after_stream(bool stream_first, bool stored, bool refused_before) {
    return stream_first && park_asks_other_route(stored, refused_before);
}

/// Whether a disk spill that captured an image should release it and stream from the session once before `disk.put`:
/// `SavedConversation::bytes()` also charges vector capacities, so `actual_bytes` can exceed `queue_cap` after the
/// pre-capture estimate passed.  Preserves forced `image` mode and never retries a stream already attempted.
constexpr bool spill_streams_after_capture(ParkModeRoute mode, bool can_stream, bool stream_tried,
                                           uint64_t actual_bytes, uint64_t queue_cap) {
    return !stream_tried && actual_bytes > queue_cap &&
           park_route(mode, can_stream, /*tier_refuses=*/true, /*ram_admits=*/true) == ParkRoute::Stream;
}

}  // namespace basalt::program::serve
