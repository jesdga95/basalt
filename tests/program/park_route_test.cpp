// tests/program/park_route_test.cpp - which route a park asks for first, and what a stream refused before it began
// leaves standing (header-only, CPU).  See src/program/serve/park_route.hpp.
#include "program/serve/park_route.hpp"

#include <cstdio>
#include <string>

using basalt::program::serve::ParkModeRoute;
using basalt::program::serve::ParkRoute;
using basalt::program::serve::idle_slot_asks_ram_after_stream;
using basalt::program::serve::idle_slot_prefers_stream;
using basalt::program::serve::park_asks_other_route;
using basalt::program::serve::park_route;

namespace {
int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

const char* mode_name(ParkModeRoute mode) {
    switch (mode) {
        case ParkModeRoute::Stream: return "--conversation-cache-park-mode=stream";
        case ParkModeRoute::Image: return "--conversation-cache-park-mode=image";
        case ParkModeRoute::Auto: break;
    }
    return "--conversation-cache-park-mode=auto";
}

const char* route_name(ParkRoute route) { return route == ParkRoute::Stream ? "written from the session" : "held as a whole image"; }

void route_case(ParkModeRoute mode, bool can_stream, bool tier_refuses, bool ram_admits, ParkRoute want) {
    const std::string what = std::string(mode_name(mode)) + ", " +
                             (can_stream ? "a model that streams its cells" : "a model that copies its cells") + ", " +
                             (tier_refuses ? "the RAM tier refuses a park that size" : "the RAM tier would hold the park") +
                             ", " + (ram_admits ? "RAM admits the image" : "RAM cannot admit the image") +
                             ": the route is " + route_name(want);
    check(park_route(mode, can_stream, tier_refuses, ram_admits) == want, what);
}

void ask_case(bool stored, bool refused_before, bool want) {
    const std::string what = std::string("the stream ") + (stored ? "stored the park" : "did not store the park") +
                             ", it " + (refused_before ? "was refused before it began" : "failed after it began") + ": " +
                             (want ? "the route not chosen is asked for the park" : "no second route is asked");
    check(park_asks_other_route(stored, refused_before) == want, what);
}
}  // namespace

int run_park_route_test() {
    // auto: only a park that was never going to stay in RAM leaves the card written from the session
    route_case(ParkModeRoute::Auto, true, false, true, ParkRoute::Image);
    route_case(ParkModeRoute::Auto, true, false, false, ParkRoute::Stream);
    route_case(ParkModeRoute::Auto, true, true, true, ParkRoute::Stream);
    route_case(ParkModeRoute::Auto, true, true, false, ParkRoute::Stream);
    // stream: the disk tier takes the park wherever it can, whatever RAM could have held
    route_case(ParkModeRoute::Stream, true, false, true, ParkRoute::Stream);
    route_case(ParkModeRoute::Stream, true, true, false, ParkRoute::Stream);
    // image: the single route Basalt had before the flag, whatever the tiers say
    route_case(ParkModeRoute::Image, true, false, false, ParkRoute::Image);
    route_case(ParkModeRoute::Image, true, true, true, ParkRoute::Image);
    // a model that copies its cells rather than writing them has no stream to ask for, in any mode
    route_case(ParkModeRoute::Stream, false, false, false, ParkRoute::Image);
    route_case(ParkModeRoute::Stream, false, true, false, ParkRoute::Image);
    route_case(ParkModeRoute::Auto, false, false, false, ParkRoute::Image);
    route_case(ParkModeRoute::Auto, false, true, true, ParkRoute::Image);

    ask_case(true, false, false);
    ask_case(true, true, false);
    ask_case(false, true, true);
    ask_case(false, false, false);

    // idle slot prefers streaming only in stream mode when the disk tier can actually stream this conversation
    check(!idle_slot_prefers_stream(ParkModeRoute::Auto, true), "auto does not skip RAM first on an idle slot");
    check(!idle_slot_prefers_stream(ParkModeRoute::Auto, false), "auto without disk stream checks RAM first");
    check(!idle_slot_prefers_stream(ParkModeRoute::Image, true), "image does not skip RAM first on an idle slot");
    check(!idle_slot_prefers_stream(ParkModeRoute::Image, false), "image without disk stream checks RAM first");
    check(idle_slot_prefers_stream(ParkModeRoute::Stream, true), "stream mode skips RAM first when disk can stream");
    check(!idle_slot_prefers_stream(ParkModeRoute::Stream, false), "stream mode checks RAM when disk cannot stream");

    // spill_to_disk passes (snapshot > disk_queue_cap) as tier_refuses: over-cap images stream in auto even when RAM admits
    check(park_route(ParkModeRoute::Auto, true, /*queue_refuses=*/true, /*ram_admits=*/true) == ParkRoute::Stream,
          "auto streams a disk spill larger than disk_queue_cap even when free RAM admits the snapshot");
    check(park_route(ParkModeRoute::Auto, true, /*queue_refuses=*/false, /*ram_admits=*/true) == ParkRoute::Image,
          "auto queues a disk spill within disk_queue_cap when free RAM admits the snapshot");
    check(park_route(ParkModeRoute::Stream, true, /*queue_refuses=*/false, /*ram_admits=*/true) == ParkRoute::Stream,
          "stream mode writes a disk spill from the session even within disk_queue_cap");
    check(park_route(ParkModeRoute::Image, true, /*queue_refuses=*/true, /*ram_admits=*/false) == ParkRoute::Image,
          "image mode never streams a disk spill even over disk_queue_cap or short on RAM");

    // RAM fallback after a refused stream runs only when stream went first and was refused before starting
    check(idle_slot_asks_ram_after_stream(true, false, true), "stream-first refused before start asks RAM");
    check(!idle_slot_asks_ram_after_stream(true, false, false), "stream-first failed after start does not ask RAM");
    check(!idle_slot_asks_ram_after_stream(true, true, false), "stream-first stored does not ask RAM");
    check(!idle_slot_asks_ram_after_stream(true, true, true), "stream-first stored does not ask RAM even if flagged");
    check(!idle_slot_asks_ram_after_stream(false, false, true), "RAM-first does not re-ask RAM after refused stream");
    check(!idle_slot_asks_ram_after_stream(false, false, false), "RAM-first does not re-ask RAM after failed stream");
    check(!idle_slot_asks_ram_after_stream(false, true, false), "RAM-first stored does not re-ask RAM");

    std::printf(failures ? "FAIL\n" : "PASS\n");
    return failures ? 1 : 0;
}
