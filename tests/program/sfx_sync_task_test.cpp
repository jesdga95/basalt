// tests/program/sfx_sync_task_test.cpp - host unit tests for SfxSyncTask lifecycle and failure paths (CPU only).
#include "sfx_sync_task.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace {

using basalt::program::serve::SfxSyncTask;

int g_checks = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_ineligible_skips_spawn() {
    SfxSyncTask task;
    std::atomic<int> calls{0};
    task.start(false, [&] { calls.fetch_add(1); });
    check(!task.joinable(), "ineligible start must not spawn a thread");
    check(!task.finish(1024), "finish on ineligible task returns false");
    check(!task.consume_synced(1024), "consume_synced after ineligible returns false");
    check(calls.load() == 0, "ineligible callback must not run");
}

void test_success_is_one_shot_and_checks_length() {
    SfxSyncTask task;
    std::atomic<int> calls{0};
    task.start(true, [&] { calls.fetch_add(1); });
    check(task.finish(2048), "finish returns true after successful sync");
    check(!task.joinable(), "thread is joined after finish");
    check(calls.load() == 1, "worker ran once");
    check(!task.consume_synced(2047), "mismatched length must return false");
    check(!task.consume_synced(2048), "mismatched consume must clear synced state");

    task.start(true, [&] { calls.fetch_add(1); });
    check(task.finish(2048), "second finish returns true");
    check(task.consume_synced(2048), "matching length returns true once");
    check(!task.consume_synced(2048), "second consume must return false");
    check(calls.load() == 2, "second worker ran once");
}

void test_worker_exception_falls_back_cleanly() {
    SfxSyncTask task;
    task.start(true, [&] { throw std::runtime_error("boom"); });
    check(!task.finish(4096), "throwing worker marks finish false");
    check(!task.consume_synced(4096), "throwing worker leaves state unsynced");
}

void test_overlap_and_scope_unwind_on_exception() {
    SfxSyncTask task;
    std::atomic<bool> worker_entered{false};
    std::atomic<bool> caller_left{false};
    std::atomic<bool> worker_done{false};
    try {
        struct Guard {
            SfxSyncTask& t;
            size_t n;
            explicit Guard(SfxSyncTask& task_ref, size_t len) : t(task_ref), n(len) {}
            ~Guard() { t.finish(n); }
        } guard{task, 1024};

        task.start(true, [&] {
            worker_entered.store(true, std::memory_order_release);
            while (!caller_left.load(std::memory_order_acquire)) {}
            worker_done.store(true, std::memory_order_release);
        });
        while (!worker_entered.load(std::memory_order_acquire)) {}
        caller_left.store(true, std::memory_order_release);
        throw std::runtime_error("simulated prefill error");
    } catch (const std::runtime_error&) {
    }
    check(!task.joinable(), "guard unwind must join worker");
    check(worker_done.load(), "worker must complete before guard unwind returns");
    check(task.consume_synced(1024), "completed worker before unwind is recorded");
}

void test_double_start_and_destructor_join() {
    std::atomic<int> count{0};
    {
        SfxSyncTask task;
        task.start(true, [&] { count.fetch_add(1); });
        task.start(true, [&] { count.fetch_add(1); });
        check(task.joinable(), "second start owns live or finished thread");
    }
    check(count.load() == 2, "double start and destructor must join both threads");
}

}  // namespace

int main() {
    test_ineligible_skips_spawn();
    test_success_is_one_shot_and_checks_length();
    test_worker_exception_falls_back_cleanly();
    test_overlap_and_scope_unwind_on_exception();
    test_double_start_and_destructor_join();
    std::printf("sfx_sync_task_test: ok (%d checks)\n", g_checks);
    return 0;
}
