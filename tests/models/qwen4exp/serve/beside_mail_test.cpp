// tests/models/qwen4exp/serve/beside_mail_test.cpp - a chunk's worker posts work to the serving thread: the work runs on
// the serving thread and only inside service(), run() returns after it ran, a call off the worker (or outside enter/leave)
// runs at once, and drain() keeps serving posted work until the worker's layers are done.
#include "models/qwen4exp/serve/beside_mail.hpp"
#include "basalt/platform/clock.hpp"

#include <atomic>
#include <cstdio>
#include <new>
#include <thread>

namespace {
using basalt::models::qwen4exp::serve::BesideMail;

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// the serving thread's loop: services until the worker is done
void serve_until(BesideMail& m, const std::atomic<bool>& done) {
    while (!done.load()) {
        m.service();
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
}

void test_throw_returns_to_worker() {
    BesideMail m;
    std::atomic<bool> done{false};
    bool caught = false, reused = false;
    std::thread worker([&] {
        m.enter();
        try {
            m.run([] { throw std::bad_alloc(); });
        } catch (const std::bad_alloc&) {
            caught = true;
        }
        m.run([&] { reused = true; });
        m.leave();
        done = true;
    });
    try {
        serve_until(m, done);
    } catch (...) {
        check(false, "a posted exception escaped service");
    }
    worker.join();
    check(caught && reused, "a failed job wakes the worker and the next job succeeds");
}

void test_posted_work_runs_on_server() {
    BesideMail m;
    const std::thread::id server = std::this_thread::get_id();
    std::atomic<bool> done{false};
    int ran = 0;
    bool on_server = true, after = false;
    std::thread worker([&] {
        m.enter();
        for (int i = 0; i < 100; ++i)
            m.run([&] {
                on_server = on_server && std::this_thread::get_id() == server;
                ++ran;
            });
        after = ran == 100;   // run() returned only once the work ran
        m.leave();
        done = true;
    });
    serve_until(m, done);
    worker.join();
    check(ran == 100, "every posted job ran once");
    check(on_server, "posted work ran on the serving thread");
    check(after, "run() returns after its work ran");
}

void test_inline_off_worker() {
    BesideMail m;
    int ran = 0;
    m.run([&] { ++ran; });   // no chunk beside: at once
    check(ran == 1, "outside enter/leave, run() runs at once");
    std::atomic<bool> entered{false}, release{false};
    std::thread worker([&] {
        m.enter();
        entered = true;
        while (!release.load()) std::this_thread::sleep_for(std::chrono::microseconds(20));
        m.leave();
    });
    while (!entered.load()) std::this_thread::sleep_for(std::chrono::microseconds(20));
    m.run([&] { ++ran; });   // the serving thread itself, while a chunk is beside: at once, no deadlock
    check(ran == 2, "on the serving thread, run() runs at once while a chunk is beside");
    check(m.on(), "on() while the worker is between enter and leave");
    release = true;
    worker.join();
    check(!m.on(), "off after leave");
}

void test_drain_serves_until_layers_done() {
    BesideMail m;
    std::atomic<bool> busy{true}, done{false};
    int ran = 0;
    std::thread worker([&] {
        m.enter();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        m.run([&] { ++ran; });   // the chunk's on_chunk while the server drains
        busy = false;            // the layers are done
        m.run([&] { ++ran; });   // the epilogue
        m.leave();
        done = true;
    });
    m.drain(busy);
    check(!busy.load() && ran == 1, "drain served the posted work and returned when the layers were done");
    serve_until(m, done);
    worker.join();
    check(ran == 2, "work posted after the drain runs at the next service");
}

// PromptRead::read's order: the job that lays the buffers out marks the layers busy, so a drain right after it waits for them
void test_busy_from_the_job_on() {
    bool waited = true;
    for (int i = 0; i < 200; ++i) {
        BesideMail m;
        std::atomic<bool> busy{false}, laid_out{false}, layers_done{false}, done{false};
        std::thread worker([&] {
            m.enter();
            m.run([&] {
                busy = true;
                laid_out = true;
            });
            std::this_thread::sleep_for(std::chrono::microseconds(50));   // the layers
            layers_done = true;
            busy = false;
            m.leave();
            done = true;
        });
        while (!laid_out.load()) m.service();
        m.drain(busy);
        waited = waited && layers_done.load();
        serve_until(m, done);
        worker.join();
    }
    check(waited, "a drain right after the layout job waits for the layers");
}

}  // namespace

int main() {
    test_posted_work_runs_on_server();
    test_throw_returns_to_worker();
    test_inline_off_worker();
    test_drain_serves_until_layers_done();
    test_busy_from_the_job_on();
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
