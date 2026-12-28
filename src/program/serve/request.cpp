// src/program/serve/request.cpp - ordered execution of one request.
#include "err_line.hpp"
#include "request.hpp"

namespace basalt::program::serve {

Request::~Request() {
    try {
        return_incoming();
        if (behind_next_block >= 0 && slot_b >= 0 && (size_t) slot_b < runtime_.bs.size()) {
            const BSlot& sl = runtime_.bs[(size_t) slot_b];
            // An admitted slot owns the blocks until its batch windows finish.
            if (cancelled || (!sl.active && !sl.cached)) runtime_.release_ahead_lease(slot_b);
        }
    } catch (const std::bad_alloc&) {
        // Returning a cache loan is best effort while unwinding a failed request.
        drop_incoming();
    }
}

void Request::return_incoming() {
    if (!incoming || !incoming_lent) return;
    incoming_lent = false;
    if (incoming->from_slot) {
        const bool untiered = runtime_.bs.size() == 1 && !runtime_.conversations->enabled() && !runtime_.disk.enabled();
        // A sole untiered park belongs to the displaced conversation when one was captured.
        if (!untiered || runtime_.conversations->slot_size() == 0) {
            const size_t limit = runtime_.conversations->has_recyclable_slot()
                ? runtime_.park_recycle_limit(runtime_.park_prefault_segments((int64_t) incoming->live.ids.size())) : 0;
            (void) runtime_.conversations->put_back(std::move(*incoming), runtime_.bs.size(), limit);
        }
    } else {
        (void) runtime_.conversations->put_back(std::move(*incoming), runtime_.bs.size());
    }
}

Flow Request::execute() {
    if (basalt::core::diagnostics().decode_timing) first_token_timing.emplace(Clock::now());
    struct Scope {   // what tells the idle conversations' parking where this request works, until it ends
        Runtime& r;
        ~Scope() { r.solo_out = nullptr; r.solo_busy = false; r.park_keep = -1; }
    } scope{runtime_};
    auto finish_request = [&](Flow flow) -> Flow {
        if (decode_adapter_on) {
            set_adapter(0);
            decode_adapter_on = false;
            neutral_snap.reset();
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.live_ok = false;
            runtime_.adapter_cached = 0;
        }
        if (flow == Flow::next) {
            runtime_.admit_slot = -1;
            if (!leave_in_slot()) {
                emit_err("%s", runtime_.err.c_str());
                return Flow::error;
            }
            runtime_.release_unheld_slots();   // what the request's slot no longer keeps goes back to the KV pool
            std::fflush(stdout);
        } else if (flow == Flow::error) {
            std::fflush(stdout);
        }
        return flow;
    };
    if (const Flow flow = parse(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = prepare_prompt(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = restore(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = read_prompt(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = decode(); flow != Flow::proceed) return finish_request(flow);
    return finish_request(complete());
}

}  // namespace basalt::program::serve
