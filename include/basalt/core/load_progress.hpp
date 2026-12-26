#pragma once
// Progress lines for the startup load, one per line on stderr:
//
//   basalt load: planning                      the start is deciding where everything goes (nothing placed yet)
//   basalt load: total <bytes>                 the bytes the whole start places, once, before any is placed
//   basalt load: weights <done> <total>        every byte placed so far, wherever it went (a card, a second card, RAM)
//   basalt load: stages <target>, ...          where the pass will place, in order, separated by ", ": each card
//                                              (`cuda<N>`, the main card first, one card after the other), then host
//                                              memory (`ram`) and the parts the plan names, as it queues them; once,
//                                              before the first `into`
//   basalt load: into <target>                 where the pass places now, one of the stages: a label of the one bar,
//                                              not a phase of its own
//   basalt load: share <target> <done> <total> one part of the total, from the plan: a destination (`cuda<N>` or
//                                              `ram`) or a part the plan names (`n-gram table`: a name is words, the
//                                              two numbers end the line); once per part with done 0 before the first
//                                              byte (a part the plan writes is listed even when it counts nothing, and
//                                              the totals sum to the start's total); again for the stage it places
//                                              into whenever the weights line prints, and once with done == total
//                                              when its last byte lands, whichever stage the pass is in
//   basalt load: kv [slot|draft ]<target> <bytes> <tokens>
//                                              the session state (KV and recurrent state) backed on a device
//                                              (`cuda<N>`) for a context of <tokens>; an allocation, not a load.
//                                              No kind: the solo session; `slot`: one batch slot's session; `draft`:
//                                              the draft layer's K/V.  A state that grows with its conversations backs
//                                              less than its context takes: how far it grows is the session's INFO
//                                              word at READY (core::kv_room_word).
//
// A start plans everything first and places it in one pass (place_start in loader.hpp): the total is what that pass
// places, announced once before its first byte, and never changes.  The loader counts every item it places; the one
// counter reads 0 to the total over the whole load.  A line is printed when the counter has advanced by 1% of the total
// or 250 ms have passed, and once with done == total at complete().  A start that places more or less than it announced
// is a miscount: it is reported once as a warning (and stops a debug build) and the total stays as announced.
// Thread safe.
#include <cassert>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"

namespace basalt::core {

class LoadProgress {
public:
    /// Announces the bytes the whole start places (before the first is placed).  A start is one announcement: the
    /// counters are its own, so a second start in the same process (a test's two loads, an in-process reload) begins
    /// at 0 rather than climbing past the new total on the first byte.
    static void announce_total(uint64_t bytes);
    /// Each part of the total, `(target, bytes)` in the order the pass places them: announced once per start, before
    /// the first byte; placed() names a part by its index here.
    static void shares(const std::vector<std::pair<std::string, uint64_t>>& parts);
    /// Bytes landed in destination `share` (an index of shares(), -1: none announced), from any thread; outside a
    /// start (no total announced) they are not a start's.
    static void placed(uint64_t bytes, int share = -1);
    /// Where the pass will place, in order (`cuda<N>`..., then `ram` and the named parts): announced once, before the
    /// first `into`.
    static void stages(const std::vector<std::string>& targets);
    /// Where the pass places from now on (one of the stages), once per change; the bar keeps its one total.
    static void into(const std::string& target);
    /// The start begins planning: the first line, before the total.
    static void planning() { basalt::log::info("basalt load", "planning"); }
    /// The load is over: the final line, done == total.
    static void complete();
    /// Reports the session state backed on a device (not part of the weights) for a context of `tokens`.
    /// `kind` is "" (the solo session), "slot" or "draft".
    static void kv(const std::string& target, uint64_t bytes, int64_t tokens, const char* kind = "");
    /// The target of a device ordinal: "cuda<N>".
    static std::string cuda(int device) { return "cuda" + std::to_string(device); }

private:
    using Clock = std::chrono::steady_clock;
    struct Share {
        std::string target;
        uint64_t total = 0, done = 0;
        bool finished = false;
    };
    struct W {
        uint64_t total = 0, done = 0, placed = 0, last_done = ~0ull;
        bool announced = false, miscounted = false;
        std::string into;
        std::vector<Share> shares;
        Clock::time_point last{};
    };
    static std::mutex& weights_mu() { static std::mutex m; return m; }
    static W& weights() { static W w; return w; }
    static bool due(uint64_t done, uint64_t last_done, uint64_t total, Clock::time_point last);
    static void miscount_locked(const char* how);
    static void print_share_locked(const Share& s);
    static void print_weights_locked();
};

}  // namespace basalt::core
