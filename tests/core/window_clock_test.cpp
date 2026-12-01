// tests/core/window_clock_test.cpp - the shared window timers (core/window_clock.hpp): add() on an owner thread
// lands in its part while a plain thread's work lands in the side totals (also with an Owner of its own, and the
// main thread both ways), Owner nesting restores the previous flag, a Timer around a ~2 ms sleep adds at least
// 1.5 ms to its part (and to the side totals off the owner thread), the totals only ever grow, fill() converts
// the owner's totals to milliseconds, and a Timer pushes a ring event only when its span reaches kRingMinNs:
// shorter pushes nothing, longer pushes exactly one.  Every check compares before/after differences: the totals
// are process-wide running sums.
#include "basalt/core/window_clock.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>

namespace wc = basalt::core::window_clock;
namespace trace = basalt::core::trace;

static int g_fail = 0;
#define CHECK(c)                                                                          \
    do {                                                                                  \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

constexpr int64_t kMs = 1000000;   // one millisecond in ns

void add_lands_where_the_thread_says() {
    const wc::Totals before = wc::read();
    {
        wc::Owner o;
        CHECK(wc::t_owner);
        wc::add(wc::Part::gpu_wait, 1000);
        wc::add(wc::Part::cpu_offload, 2000);
        wc::add(wc::Part::launch, 3000);
    }
    CHECK(!wc::t_owner);   // the dtor restored the flag
    const wc::Totals after = wc::read();
    CHECK(after.gpu_wait - before.gpu_wait == 1000);
    CHECK(after.cpu_offload - before.cpu_offload == 2000);
    CHECK(after.launch - before.launch == 3000);
    CHECK(after.side_gpu_wait == before.side_gpu_wait && after.side_cpu == before.side_cpu);

    // a thread with no Owner is not the window owner: its work belongs to no part of this window
    int owner_flag = -1;
    std::thread side([&] {
        owner_flag = wc::t_owner ? 1 : 0;
        wc::add(wc::Part::gpu_wait, 11);
        wc::add(wc::Part::cpu_offload, 22);
        wc::add(wc::Part::launch, 33);
    });
    side.join();
    CHECK(owner_flag == 0);
    const wc::Totals off = wc::read();
    CHECK(off.side_gpu_wait - after.side_gpu_wait == 11);   // waiting for the GPU stays its own kind
    CHECK(off.side_cpu - after.side_cpu == 55);             // offloaded work and launches are one side total
    CHECK(off.gpu_wait == after.gpu_wait && off.cpu_offload == after.cpu_offload && off.launch == after.launch);

    // a thread that takes an Owner of its own counts into the parts: the flag is per thread, not process-wide
    std::thread owner([&] {
        const wc::Totals b = wc::read();
        wc::Owner o;
        CHECK(wc::t_owner);
        wc::add(wc::Part::gpu_wait, 44);
        wc::add(wc::Part::launch, 55);
        const wc::Totals a = wc::read();
        CHECK(a.gpu_wait - b.gpu_wait == 44 && a.launch - b.launch == 55);
        CHECK(a.side_gpu_wait == b.side_gpu_wait && a.side_cpu == b.side_cpu);
    });
    owner.join();
    const wc::Totals on = wc::read();
    CHECK(on.gpu_wait - off.gpu_wait == 44);
    CHECK(on.launch - off.launch == 55);
    CHECK(on.side_gpu_wait == off.side_gpu_wait && on.side_cpu == off.side_cpu);
}

void main_thread_with_and_without_an_owner() {
    // the same thread twice: outside every Owner its Timer is side work, inside one it is the window's own
    const wc::Totals b = wc::read();
    { wc::Timer t(wc::Part::gpu_wait); std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
    const wc::Totals mid = wc::read();
    CHECK(mid.side_gpu_wait - b.side_gpu_wait >= 1500 * 1000);
    CHECK(mid.gpu_wait == b.gpu_wait && mid.cpu_offload == b.cpu_offload && mid.launch == b.launch);
    {
        wc::Owner o;
        { wc::Timer t(wc::Part::gpu_wait); std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
    }
    const wc::Totals a = wc::read();
    CHECK(a.gpu_wait - mid.gpu_wait >= 1500 * 1000);
    CHECK(a.side_gpu_wait == mid.side_gpu_wait && a.side_cpu == mid.side_cpu);
}

void owner_nesting() {
    CHECK(!wc::t_owner);
    {
        wc::Owner outer;
        CHECK(wc::t_owner);
        {
            wc::Owner inner;
            CHECK(wc::t_owner);
            const wc::Totals b = wc::read();
            wc::add(wc::Part::launch, 7);   // nested: still the owner's work
            CHECK(wc::read().launch - b.launch == 7);
        }
        CHECK(wc::t_owner);   // the inner Owner restored the flag the outer one set
        const wc::Totals b = wc::read();
        wc::add(wc::Part::launch, 8);
        CHECK(wc::read().launch - b.launch == 8);
    }
    CHECK(!wc::t_owner);
    const wc::Totals b = wc::read();
    wc::add(wc::Part::launch, 9);   // outside every Owner
    CHECK(wc::read().side_cpu - b.side_cpu == 9);
}

void timer_times_its_span() {
    const wc::Totals before = wc::read();
    {
        wc::Owner o;
        { wc::Timer gpu(wc::Part::gpu_wait); std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
        { wc::Timer off(wc::Part::cpu_offload); std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
        { wc::Timer go(wc::Part::launch); std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
    }
    const wc::Totals after = wc::read();
    CHECK(after.gpu_wait - before.gpu_wait >= 1500 * 1000);
    CHECK(after.cpu_offload - before.cpu_offload >= 1500 * 1000);
    CHECK(after.launch - before.launch >= 1500 * 1000);
    CHECK(after.side_gpu_wait == before.side_gpu_wait && after.side_cpu == before.side_cpu);

    // the same Timer off the owner thread: gpu_wait to side_gpu_wait, the host work to side_cpu
    std::thread side([&] {
        { wc::Timer gpu(wc::Part::gpu_wait); std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
        { wc::Timer go(wc::Part::launch); std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
    });
    side.join();
    const wc::Totals off = wc::read();
    CHECK(off.side_gpu_wait - after.side_gpu_wait >= 1500 * 1000);
    CHECK(off.side_cpu - after.side_cpu >= 1500 * 1000);
    CHECK(off.gpu_wait == after.gpu_wait && off.cpu_offload == after.cpu_offload && off.launch == after.launch);
}

void totals_grow_and_fill_converts() {
    const wc::Totals before = wc::read();
    {
        wc::Owner o;
        wc::add(wc::Part::launch, 2 * kMs + kMs / 2);   // exactly 2.5 ms
    }
    const wc::Totals after = wc::read();
    CHECK(after.gpu_wait >= before.gpu_wait && after.cpu_offload >= before.cpu_offload);
    CHECK(after.launch >= before.launch && after.side_gpu_wait >= before.side_gpu_wait);
    CHECK(after.side_cpu >= before.side_cpu);

    basalt::core::WindowParts p;
    wc::fill(p);
    CHECK(p.host_ms == 0);   // nothing times host work yet
    CHECK(p.gpu_wait_ms == (double) after.gpu_wait / 1e6);
    CHECK(p.cpu_offload_ms == (double) after.cpu_offload / 1e6);
    CHECK(p.launch_ms == (double) after.launch / 1e6);
    CHECK(std::fabs(p.launch_ms - (double) before.launch / 1e6 - 2.5) < 1e-6);
    CHECK(p.gpu_wait_ms == (double) before.gpu_wait / 1e6);
    CHECK(p.cpu_offload_ms == (double) before.cpu_offload / 1e6);
}

// runs last in main: the ring checks hold the rings on only for their own two Timers
void ring_events_respect_the_min_span() {
    trace::enable_rings(64);
    trace::bind_lane(0);   // an unbound thread's events reach no ring at all (trace_ring.hpp)
    trace::Ring* const r = trace::lane_ring(0);
    CHECK(r != nullptr);
    trace::Event out[4];
    { wc::Timer short_span(wc::Part::launch); }   // far below kRingMinNs: the recorder sees nothing
    CHECK(r->drain(out, 4) == 0);
    { wc::Timer long_span(wc::Part::launch); std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    CHECK(r->drain(out, 4) == 1);   // one event for the span over the minimum
    CHECK(out[0].kind == 0 && out[0].lane == 0 && out[0].site == (uint8_t) trace::Site::launch);
    CHECK(out[0].t1_ns >= out[0].t0_ns && out[0].payload == 0 && out[0].slot == -1);
    trace::disable_rings();
}

}  // namespace

int main() {
    add_lands_where_the_thread_says();
    main_thread_with_and_without_an_owner();
    owner_nesting();
    timer_times_its_span();
    totals_grow_and_fill_converts();
    ring_events_respect_the_min_span();
    if (g_fail) return 1;
    std::printf("window_clock_test: all passed\n");
    return 0;
}
