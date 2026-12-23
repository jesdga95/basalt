// src/program/serve/park_route.hpp - which way a park takes to the disk tier, and what a refused write leaves
// standing (header-only, CPU; the serve loop's parks: src/program/serve/session_*.cpp).
//
// A parked conversation reaches the disk tier one of two ways.  `image` copies the whole thing into RAM and hands
// the copy to the writer; that is what Basalt did before --conversation-cache-park-mode existed, and it is what
// --conversation-cache-park-mode=image still does.  `stream` writes it off the card a piece at a time from the
// session's own KV, so no image of it is ever held.  The routes differ only in how much pageable RAM a park holds
// while it is on its way, which makes the choice a RAM decision and not a retention one: a stream refused BEFORE it
// began wrote nothing and spent no admission, so the route not chosen is asked for the same park.  Asking tiers in
// the order the mode prefers, each at most once, is what keeps retention the same as the single route.
#pragma once

namespace basalt::program::serve {

enum class ParkRoute { Image, Stream };

/// --conversation-cache-park-mode, in the terms the routing chooses between (CommonOptions' own enum maps onto it).
enum class ParkModeRoute { Auto, Stream, Image };

/// Which route a park asks for first.
///   can_stream: this model's KV can be written from the session a piece at a time (`streams_cells`);
///   tier_refuses: the target image tier (the RAM cache, or the writer's queue in spill_to_disk) refuses this size;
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
constexpr bool idle_slot_prefers_stream(ParkModeRoute mode, bool disk_can_stream) {
    return mode == ParkModeRoute::Stream && disk_can_stream;
}

/// Whether an idle slot whose stream attempt did not store the park asks the RAM tier next. True only when the
/// slot skipped RAM to try the stream first and the stream was refused before it began; if RAM was already asked
/// before the stream, it is not asked a second time.
constexpr bool idle_slot_asks_ram_after_stream(bool stream_first, bool stored, bool refused_before) {
    return stream_first && park_asks_other_route(stored, refused_before);
}

}  // namespace basalt::program::serve
