// include/basalt/models/qwen4exp/decode/ring_drain_watch.hpp - the detection-only tripwire that flags a verify window
// launching before the previous window's CPU experts drained the expert rings (Verifier::ring_watch_).
#pragma once

#include <cstdint>

namespace basalt::core {

/// The expert rings are reused across windows, so a window that launches before the previous window's CPU experts have
/// finished reading them races the route kernel's next write into x_m.  This is a detection-only tripwire - it warns,
/// it does not prevent: note_launch() reports whether the caller should warn (at most once per stall episode) and
/// note_drain() records that the launched windows' experts are done.  Pure state, no I/O, so it is unit-testable on
/// the host (tests/models/qwen4exp/ring_drain_watch_test.cpp).
struct RingDrainWatch {
    uint32_t launched = 0;   ///< windows launched so far
    uint32_t drained = 0;    ///< sequence of the last launched window whose CPU experts drained the rings
    bool warned = false;     ///< a stall has already been reported; re-arms once drained catches up

    /// Records a launched window.  Returns true when the caller should warn: this is not the first window and the
    /// previous one had not drained.  At most one warning per stall episode; re-arms once drained catches up.
    bool note_launch() {
        ++launched;
        if (launched >= 2 && drained + 1 < launched) {
            if (warned) return false;
            warned = true;
            return true;
        }
        warned = false;
        return false;
    }

    /// Records that every launched window's CPU experts have drained (a window's experts finished, or a TP peer's
    /// window completed).
    void note_drain() { drained = launched; }

    /// True when a window has launched whose predecessor had not drained.
    bool undrained() const { return launched >= 2 && drained + 1 < launched; }
};

}  // namespace basalt::core