// tests/core/doorbell_nap_test.cpp - idle backoff and sleep parking for core::DoorbellNap:
// pure backoff schedule, direct wait_idle checks, low idle wakeup rate, zero wakeups while parked, wake/ring/stop.
#include "basalt/core/doorbell_nap.hpp"

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace core = basalt::core;
using Clock = std::chrono::steady_clock;
using ms = std::chrono::milliseconds;

static int g_fail = 0;
#define CHECK(c)                                                                          \
    do {                                                                                  \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

bool wait_until(std::chrono::milliseconds limit, auto&& pred) {
    const auto deadline = Clock::now() + limit;
    while (!pred()) {
        if (Clock::now() >= deadline) return false;
        std::this_thread::sleep_for(ms(1));
    }
    return true;
}

void pure_schedule() {
    CHECK(core::DoorbellNap::kSpin == ms(20));
    CHECK(core::DoorbellNap::kNapMin == ms(1));
    CHECK(core::DoorbellNap::kNapHold == ms(1000));
    CHECK(core::DoorbellNap::kNapMax == ms(20));

    CHECK(core::doorbell_nap_for(ms::min()) == ms(1));
    CHECK(core::doorbell_nap_for(ms(-50)) == ms(1));
    CHECK(core::doorbell_nap_for(ms(0)) == ms(1));
    CHECK(core::doorbell_nap_for(ms(20)) == ms(1));
    CHECK(core::doorbell_nap_for(ms(999)) == ms(1));
    CHECK(core::doorbell_nap_for(ms(1000)) == ms(1));

    CHECK(core::doorbell_nap_for(ms(1001)) == ms(2));
    CHECK(core::doorbell_nap_for(ms(1002)) == ms(2));
    CHECK(core::doorbell_nap_for(ms(1003)) == ms(4));
    CHECK(core::doorbell_nap_for(ms(1006)) == ms(4));
    CHECK(core::doorbell_nap_for(ms(1007)) == ms(8));
    CHECK(core::doorbell_nap_for(ms(1014)) == ms(8));
    CHECK(core::doorbell_nap_for(ms(1015)) == ms(16));
    CHECK(core::doorbell_nap_for(ms(1030)) == ms(16));
    CHECK(core::doorbell_nap_for(ms(1031)) == ms(20));
    CHECK(core::doorbell_nap_for(ms(100000)) == ms(20));
    CHECK(core::doorbell_nap_for(ms::max()) == ms(20));

    // Monotonic ramp from 1 ms through powers of two to the 20 ms cap.
    std::vector<int64_t> distinct;
    ms prev = core::doorbell_nap_for(ms(0));
    distinct.push_back(prev.count());
    for (int t = 1; t <= 2000; ++t) {
        const ms cur = core::doorbell_nap_for(ms(t));
        CHECK(cur >= prev);
        CHECK(cur <= ms(20));
        if (cur != prev) {
            distinct.push_back(cur.count());
            prev = cur;
        }
    }
    const std::vector<int64_t> expected{1, 2, 4, 8, 16, 20};
    CHECK(distinct == expected);
}

void wait_idle_direct() {
    core::DoorbellNap nap;
    uint32_t seen = nap.wakes_relaxed();

    auto now = Clock::now();
    auto busy = now - ms(5);
    CHECK(!nap.wait_idle(seen, busy, now, [] { return false; }));

    now = Clock::now();
    busy = now - ms(500);
    CHECK(nap.wait_idle(seen, busy, now, [] { return false; }));

    now = Clock::now();
    busy = now - ms(2000);
    const auto t0 = Clock::now();
    CHECK(nap.wait_idle(seen, busy, now, [] { return false; }));
    const auto elapsed_ms = std::chrono::duration_cast<ms>(Clock::now() - t0).count();
    CHECK(elapsed_ms >= 15);
}

struct Harness {
    core::DoorbellNap nap;
    std::atomic<uint32_t> ring{0};
    std::atomic<uint32_t> done{0};
    std::atomic<uint32_t> wakeups{0};
    std::thread server;

    explicit Harness(ms initial_idle = ms(0)) {
        server = std::thread([this, initial_idle] {
            auto busy = Clock::now() - initial_idle;
            uint32_t seen = nap.wakes_relaxed(), spins = 0;
            for (;;) {
                if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                    ring.store(0, std::memory_order_relaxed);
                    done.store(w, std::memory_order_release);
                    busy = Clock::now();
                    continue;
                }
                if (nap.stopped()) return;
                if ((++spins & 63u) != 0) continue;
                if (nap.wait_idle(seen, busy, Clock::now(),
                                  [this] { return ring.load(std::memory_order_acquire) != 0; }))
                    wakeups.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    ~Harness() {
        nap.request_stop();
        if (server.joinable()) server.join();
    }
};

void idle_backoff_and_park() {
    // Start already past kNapHold + ramp so steady-state 20 ms naps are active immediately.
    Harness h(ms(2000));

    CHECK(wait_until(ms(2000), [&] { return h.wakeups.load(std::memory_order_relaxed) >= 2; }));
    const auto t0 = Clock::now();
    const uint32_t idle_w0 = h.wakeups.load(std::memory_order_relaxed);
    std::this_thread::sleep_for(ms(300));
    const uint32_t idle_w1 = h.wakeups.load(std::memory_order_relaxed);
    const auto elapsed_ms = std::chrono::duration_cast<ms>(Clock::now() - t0).count();
    const uint32_t idle_delta = idle_w1 - idle_w0;
    const uint32_t max_expected = static_cast<uint32_t>(std::max<int64_t>(0, elapsed_ms) / 10) + 4u;
    CHECK(idle_delta >= 1u);
    CHECK(idle_delta <= max_expected);

    // Park from idle-napping state: 0 wakeups over 250 ms, even on redundant set_parked(true).
    h.nap.set_parked(true);
    CHECK(wait_until(ms(2000), [&] { return h.nap.parked() && h.nap.napping(); }));
    std::this_thread::sleep_for(ms(20));
    const uint32_t park_w0 = h.wakeups.load(std::memory_order_relaxed);
    h.nap.set_parked(true);
    std::this_thread::sleep_for(ms(250));
    const uint32_t park_w1 = h.wakeups.load(std::memory_order_relaxed);
    CHECK(park_w1 == park_w0);

    // Ring written while parked, then unparked via set_parked(false): wakes and services the ring.
    h.ring.store(1, std::memory_order_release);
    h.nap.set_parked(false);
    CHECK(wait_until(ms(2000), [&] { return h.done.load(std::memory_order_acquire) == 1; }));
    CHECK(!h.nap.parked());

    // Park directly from spinning state (before kSpin elapses): still 0 wakeups over 250 ms.
    h.nap.set_parked(true);
    CHECK(wait_until(ms(2000), [&] { return h.nap.parked() && h.nap.napping(); }));
    std::this_thread::sleep_for(ms(20));
    const uint32_t park2_w0 = h.wakeups.load(std::memory_order_relaxed);
    std::this_thread::sleep_for(ms(250));
    const uint32_t park2_w1 = h.wakeups.load(std::memory_order_relaxed);
    CHECK(park2_w1 == park2_w0);

    // Defensive wake(): clears parked and services a pending ring.
    h.ring.store(2, std::memory_order_release);
    h.nap.wake();
    CHECK(wait_until(ms(2000), [&] { return h.done.load(std::memory_order_acquire) == 2; }));
    CHECK(!h.nap.parked());

    // Ring while napping (not parked), woken via wake(): serviced cleanly.
    CHECK(wait_until(ms(2000), [&] { return h.nap.napping(); }));
    h.ring.store(3, std::memory_order_release);
    h.nap.wake();
    CHECK(wait_until(ms(2000), [&] { return h.done.load(std::memory_order_acquire) == 3; }));

    // Ring arriving while napping without wake(): picked up on the next nap timeout.
    CHECK(wait_until(ms(2000), [&] { return h.nap.napping(); }));
    h.ring.store(4, std::memory_order_release);
    CHECK(wait_until(ms(2000), [&] { return h.done.load(std::memory_order_acquire) == 4; }));

    // Stop while parked exits cleanly without hanging.
    h.nap.set_parked(true);
    CHECK(wait_until(ms(2000), [&] { return h.nap.parked() && h.nap.napping(); }));
    std::this_thread::sleep_for(ms(20));
    h.nap.request_stop();
    h.server.join();
    CHECK(h.nap.stopped());
    CHECK(!h.nap.parked());
}

}  // namespace

int main() {
    pure_schedule();
    wait_idle_direct();
    idle_backoff_and_park();
    if (g_fail) return 1;
    std::printf("doorbell_nap_test: all passed\n");
    return 0;
}
