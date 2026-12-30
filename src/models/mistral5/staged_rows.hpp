// src/models/mistral5/staged_rows.hpp - handing a staging slot's host rows to a card.
//
// The slot's next writer waits for the event recorded behind the copy, and the launches that follow read the card's copy.
// So a copy the card refused must stop the caller (the card still holds the rows staged last), and a copy it took whose
// end could not be recorded must have ended before the slot can be written again: nobody would wait for it.
#pragma once

namespace basalt::models::mistral5 {

/// `copy` queues the rows and `record` marks the copy's end; both return 0 when the card took the call. `wait` returns
/// once everything queued has ended. Returns 0, or the code that failed, after which nothing may be launched on the rows.
template <class Copy, class Record, class Wait>
int stage_rows(Copy&& copy, Record&& record, Wait&& wait) {
    if (const int e = copy()) return e;
    if (const int e = record()) {
        wait();
        return e;
    }
    return 0;
}

}  // namespace basalt::models::mistral5
