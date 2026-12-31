// tests/program/pipe_gate_test.cpp - the gate between a staged window and the KV moves: a move waits for every open
// stage 1, the stage-1 thread itself never waits, and a wait past its limit breaks the gate for good (CPU only).
#include "pipe_gate.hpp"

#include "basalt/platform/clock.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

using namespace basalt::models::qwen4exp::serve;
using Ms = std::chrono::milliseconds;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int main() {
    // 1. nothing open: the land is true at once
    {
        PipeGate g;
        CHECK(g.land(Ms(0)));
    }
    // 2. one stage 1 on another thread: the land waits for its close
    {
        PipeGate g;
        g.open();
        std::thread t([&g] {
            g.enter();
            std::this_thread::sleep_for(Ms(20));
            g.close();
        });
        CHECK(g.land(Ms(2000)));
        t.join();
    }
    // 3. a stage 1 never closed: the land breaks the gate, and every later land is false at once
    {
        PipeGate g;
        g.open();
        CHECK(!g.land(Ms(50)));
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(!g.land(Ms(2000)));
        CHECK(std::chrono::steady_clock::now() - t0 < Ms(1000));
    }
    // 4. the stage-1 thread lands on its own work: true at once, it does not wait for itself
    {
        PipeGate g;
        g.open();
        bool at_once = false;
        std::thread t([&g, &at_once] {
            g.enter();
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = g.land(Ms(2000));
            at_once = ok && std::chrono::steady_clock::now() - t0 < Ms(1000);
            g.close();
        });
        t.join();
        CHECK(at_once);
    }
    // 5. two stage 0s open, one stage 1 closed: the other one still holds the land
    {
        PipeGate g;
        g.open();
        g.open();
        std::thread t([&g] {
            g.enter();
            g.close();
        });
        t.join();
        CHECK(!g.land(Ms(50)));
    }
    // 5b. entered_here: true on the stage-1 thread only while it is inside enter, false on any other thread
    {
        PipeGate g;
        g.open();
        CHECK(!g.entered_here());
        std::atomic<bool> inside(false), release(false);
        bool own_thread = false;
        std::thread t([&] {
            g.enter();
            own_thread = g.entered_here();
            inside = true;
            while (!release) std::this_thread::sleep_for(Ms(1));
            g.close();
        });
        while (!inside) std::this_thread::sleep_for(Ms(1));
        CHECK(!g.entered_here());   // the serving thread is not the stage-1 thread
        release = true;
        t.join();
        CHECK(own_thread);
        CHECK(!g.entered_here());
    }
    // 6. experts_home: an empty range is true
    {
        const std::vector<int32_t> res = {-1, -1, -1};
        CHECK(experts_home(res, 1, 1));
    }
    // 7. experts_home: every entry 0 or more is true
    {
        const std::vector<int32_t> res = {0, 3, 7, 2};
        CHECK(experts_home(res, 0, 4));
    }
    // 8. experts_home: one -1 inside the range is false
    {
        const std::vector<int32_t> res = {0, -1, 7, 2};
        CHECK(!experts_home(res, 0, 4));
    }
    // 9. experts_home: a -1 outside [lo, hi) is true
    {
        const std::vector<int32_t> res = {-1, 0, 7, 2};
        CHECK(experts_home(res, 1, 4));
    }
    // 10. experts_home: hi past the table is clamped to the table's size
    {
        const std::vector<int32_t> res = {0, 1, 2, -1};
        CHECK(!experts_home(res, 2, 100));
        const std::vector<int32_t> ok = {0, 1, 2, 3};
        CHECK(experts_home(ok, 2, 100));
    }
    if (g_fail == 0) std::printf("pipe_gate_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
