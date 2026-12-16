// tests/core/trace_ring_test.cpp - the per-lane SPSC trace rings (core/trace_ring.hpp): the capacity rounding, the
// push/drain order, a full ring dropping the newest with the dropped count, wrap-around over many fill/drain cycles,
// a producer thread against the draining main thread (order, nothing torn, drained + dropped == pushed), the
// ring_on off switch, the lane binding, an unbound thread's events dropped and counted (unbound_dropped), and a
// trace::Scope opened with the rings off and closed after enable_rings pushing nothing.
#include "basalt/core/trace.hpp"
#include "basalt/core/trace_ring.hpp"

#include <atomic>
#include <cstdio>
#include <thread>

using namespace basalt::core::trace;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

// an event whose every field is derived from its payload, so a torn copy cannot pass intact()
Event ev(int64_t payload) {
    Event e;
    e.t0_ns = (uint64_t) payload;
    e.t1_ns = (uint64_t) payload + 1;
    e.payload = payload;
    e.site = (uint8_t) (payload % 48);
    e.kind = (uint8_t) (payload % 2);
    e.slot = (int32_t) payload;
    return e;
}

bool intact(const Event& e) {
    return (int64_t) e.t0_ns == e.payload && (int64_t) e.t1_ns == e.payload + 1 &&
           e.site == (uint8_t) (e.payload % 48) && e.kind == (uint8_t) (e.payload % 2) &&
           e.slot == (int32_t) e.payload;
}

void capacity_rounding() {
    CHECK(sizeof(Event) == 32);
    CHECK(Ring(0).capacity() == 1);
    CHECK(Ring(1).capacity() == 1);
    CHECK(Ring(3).capacity() == 4);
    CHECK(Ring(4).capacity() == 4);
    CHECK(Ring(1000).capacity() == 1024);
}

void order_and_full() {
    Ring r(4);
    CHECK(r.push(ev(10)) && r.push(ev(11)) && r.push(ev(12)));
    Event out[8];
    CHECK(r.drain(out, 8) == 3);
    CHECK(out[0].payload == 10 && out[1].payload == 11 && out[2].payload == 12);
    CHECK(intact(out[0]) && intact(out[1]) && intact(out[2]));
    CHECK(r.drain(out, 8) == 0);
    // a full ring drops the newest and counts every drop
    for (int64_t i = 0; i < 4; ++i) CHECK(r.push(ev(i)));
    CHECK(!r.push(ev(99)));
    CHECK(r.dropped() == 1);
    CHECK(!r.push(ev(98)));
    CHECK(r.dropped() == 2);
    CHECK(r.drain(out, 8) == 4);
    for (int64_t i = 0; i < 4; ++i) CHECK(out[i].payload == i);   // the four oldest survived
    CHECK(r.push(ev(5)));                                         // room again after the drain
    CHECK(r.dropped() == 2);                                      // pushing does not clear the count
}

void wrap_around() {
    Ring r(8);
    Event out[8];
    int64_t next = 0, expect = 0;
    for (int cycle = 0; cycle < 1000; ++cycle) {
        const int n_push = 1 + cycle % 8;   // varying fill, draining to empty: the indices wrap constantly
        for (int i = 0; i < n_push; ++i) CHECK(r.push(ev(next++)));
        size_t got = 0;
        while (const size_t k = r.drain(out, 8)) {
            for (size_t i = 0; i < k; ++i) {
                CHECK(out[i].payload == expect);
                CHECK(intact(out[i]));
                ++expect;
            }
            got += k;
        }
        CHECK(got == (size_t) n_push);
    }
    CHECK(next == expect);
    CHECK(r.dropped() == 0);
}

void producer_consumer() {
    enable_rings(kRingEntries);
    Ring* r = lane_ring(1);
    CHECK(r != nullptr);
    constexpr int64_t kPushed = 1000000;
    std::atomic<bool> done{false};
    std::thread prod([&] {
        bind_lane(1);   // push_event stamps lane = thread_lane
        for (int64_t i = 0; i < kPushed; ++i)
            push_event((uint8_t) (i % 2), (uint64_t) i, (uint64_t) i + 1, (uint8_t) (i % 48), i, (int32_t) i);
        done.store(true, std::memory_order_release);
    });
    Event out[4096];
    int64_t drained = 0, prev = -1;
    while (true) {
        const size_t k = r->drain(out, 4096);
        for (size_t i = 0; i < k; ++i) {
            CHECK(out[i].payload > prev);   // drained in increasing order (a drop leaves a gap, never a reorder)
            CHECK(intact(out[i]));          // none torn: every field agrees with the payload
            CHECK(out[i].lane == 1);
            prev = out[i].payload;
        }
        drained += (int64_t) k;
        if (k == 0 && done.load(std::memory_order_acquire)) break;
    }
    prod.join();
    while (const size_t k = r->drain(out, 4096)) {   // whatever is left after the producer stopped
        for (size_t i = 0; i < k; ++i) { CHECK(out[i].payload > prev); CHECK(intact(out[i])); prev = out[i].payload; }
        drained += (int64_t) k;
    }
    CHECK(prev < kPushed);
    CHECK(drained + (int64_t) r->dropped() == kPushed);
    disable_rings();
}

void off_is_a_noop() {
    bind_lane(0);                     // explicitly bound: an unbound push would drop and count, another test's point
    CHECK(lane_ring(0) == nullptr);   // not enabled
    CHECK(lane_ring(-1) == nullptr && lane_ring(kLanes) == nullptr);
    push_event(0, 1, 2, 3, 4, 5);     // off: nothing to push into, no crash
    enable_rings(16);
    Ring* r = lane_ring(0);
    CHECK(r != nullptr);
    ring_on.store(false, std::memory_order_relaxed);   // the rings exist but the switch is off
    push_event(0, 1, 2, 3, 4, 5);
    ring_on.store(true, std::memory_order_relaxed);
    Event out[4];
    CHECK(r->drain(out, 4) == 0);     // nothing went in
    push_event(0, 7, 8, 9, 10, 11);
    CHECK(r->drain(out, 4) == 1);
    CHECK(out[0].t0_ns == 7 && out[0].t1_ns == 8 && out[0].site == 9 && out[0].payload == 10);
    CHECK(out[0].kind == 0 && out[0].slot == 11 && out[0].lane == 0);
    disable_rings();
    CHECK(lane_ring(0) == nullptr);
}

void lane_binding() {
    enable_rings(16);
    bind_lane(3);
    push_event(1, 1, 2, 5, 42);
    bind_lane(0);
    Event out[4];
    Ring* r3 = lane_ring(3);
    CHECK(r3 != nullptr && r3->dropped() == 0);
    CHECK(r3->drain(out, 4) == 1);
    CHECK(out[0].payload == 42 && out[0].kind == 1 && out[0].lane == 3 && out[0].slot == -1);
    CHECK(lane_ring(0)->drain(out, 4) == 0);   // lane 0 saw nothing
    std::thread t([&] { bind_lane(7); push_event(0, 3, 4, 6, 77); });   // its own thread_lane, its own ring
    t.join();
    CHECK(lane_ring(7)->drain(out, 4) == 1);
    CHECK(out[0].payload == 77 && out[0].lane == 7);
    CHECK(lane_ring(3)->drain(out, 4) == 0);
    disable_rings();
}

void unbound_thread() {
    enable_rings(16);
    const uint64_t before = unbound_dropped();
    bind_lane(3);
    bind_lane(-1);                              // an out-of-range bind unbinds
    CHECK(thread_lane == kUnbound);
    push_event(0, 1, 2, 3, 42);                 // unbound: the event reaches no ring...
    push_event(1, 1, 2, 3, 43);
    Event out[4];
    for (int lane = 0; lane < kLanes; ++lane) CHECK(lane_ring(lane)->drain(out, 4) == 0);
    CHECK(unbound_dropped() == before + 2);     // ...and is counted on its own
    bind_lane(99); CHECK(thread_lane == kUnbound);
    bind_lane(kLanes); CHECK(thread_lane == kUnbound);
    bind_lane(kLanes - 1); CHECK(thread_lane == kLanes - 1);   // the top lane is still a bind
    bind_lane(0);
    push_event(0, 1, 2, 3, 44);
    CHECK(lane_ring(0)->drain(out, 4) == 1);
    CHECK(unbound_dropped() == before + 2);     // the bound push counted nothing
    disable_rings();
}

}  // namespace

void scope_opened_before_enable() {   // the ctor decides: a range opened with the rings off pushes nothing later
    bind_lane(0);
    CHECK(lane_ring(0) == nullptr);
    {
        Scope opened_off(Site::decode_window);   // rings off here: no clock read, ring_ false
        enable_rings(16);                        // the recorder enables the rings while this producer runs
    }
    Event out[4];
    CHECK(lane_ring(0)->drain(out, 4) == 0);     // closed after the enable: the dtor pushed nothing
    {
        Scope opened_on(Site::decode_window);    // opened with the rings on: this range goes in
    }
    CHECK(lane_ring(0)->drain(out, 4) == 1);
    CHECK(out[0].kind == 0 && out[0].lane == 0 && out[0].t1_ns >= out[0].t0_ns);
    disable_rings();
}

int main() {
    capacity_rounding();
    order_and_full();
    wrap_around();
    producer_consumer();
    off_is_a_noop();
    lane_binding();
    unbound_thread();
    scope_opened_before_enable();
    if (g_fail) return 1;
    std::printf("trace_ring_test: all passed\n");
    return 0;
}
