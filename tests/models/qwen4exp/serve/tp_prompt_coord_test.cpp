// tests/models/qwen4exp/serve/tp_prompt_coord_test.cpp - regression tests for TP=2 prompt cancel/abort coordination (#2765).
#include "models/qwen4exp/serve/tp_prompt_coord.hpp"

#include <atomic>
#include <cstdio>
#include <functional>
#include <string>
#include <thread>

namespace {

using basalt::models::qwen4exp::serve::run_tp_prompt_pair;

int fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++fails;
    }
}

struct FakeRunner {
    std::thread th;
    void run(std::function<void()> fn) { th = std::thread(std::move(fn)); }
    void join() {
        if (th.joinable()) th.join();
    }
};

// Simulates a multi-chunk prompt read on one rank: polls `sync_stop` at each step and rejects an aborted link.
bool sim_prefill(int steps, const std::atomic<bool>& link_aborted, const std::function<bool()>& sync_stop,
                 std::string& err, int fail_at = -1, const char* fail_msg = nullptr,
                 bool fail_on_cancel_drain = false) {
    if (link_aborted.load()) {
        err = "aborted link";
        return false;
    }
    for (int i = 0; i < steps; ++i) {
        if (i == fail_at) {
            err = fail_msg ? fail_msg : "rank fault";
            return false;
        }
        if (sync_stop()) {
            err = fail_on_cancel_drain ? "prefill: cudaErrorIllegalAddress" : "cancelled";
            return false;
        }
    }
    return true;
}

void test_coordinated_cancel_and_reuse() {
    std::atomic<bool> link_aborted{false};
    std::atomic<int> abort_calls{0};
    int drain_calls = 0;
    std::atomic<int> ple_aborts{0};

    // Three rounds of mid-prompt cancel followed by full prompt reads (issue #2765).
    for (int round = 0; round < 3; ++round) {
        int checks = 0;
        FakeRunner runner;
        std::string err;
        const bool ok_cancel = run_tp_prompt_pair(
            [&] { return ++checks >= 3; },
            [&](auto&& fn) { runner.run(std::forward<decltype(fn)>(fn)); },
            [&] { runner.join(); },
            [&](const auto& stop, std::string& e0) { return sim_prefill(8, link_aborted, stop, e0); },
            [&](const auto& stop, std::string& e1) { return sim_prefill(8, link_aborted, stop, e1); },
            [&] { ple_aborts.fetch_add(1); },
            [&](int) {
                abort_calls.fetch_add(1);
                link_aborted.store(true);
            },
            [&](std::string&) {
                ++drain_calls;
                return true;
            },
            err);
        check(!ok_cancel, "coordinated cancel must return false");
        check(err == "cancelled", "coordinated cancel must report cancelled");
        check(!link_aborted.load(), "coordinated cancel must not abort persistent pf_sync link");
        check(abort_calls.load() == 0, "coordinated cancel must not call abort_link");
        check(ple_aborts.load() >= round + 1, "coordinated cancel must abort stack-local ple_share to avoid async PLE deadlock");
        check(drain_calls == round + 1, "coordinated cancel must drain both devices before reuse");

        // Subsequent prompt read succeeds on the same live link without recovery.
        std::string err_next;
        const bool ok_next = run_tp_prompt_pair(
            [] { return false; },
            [&](auto&& fn) { runner.run(std::forward<decltype(fn)>(fn)); },
            [&] { runner.join(); },
            [&](const auto& stop, std::string& e0) { return sim_prefill(6, link_aborted, stop, e0); },
            [&](const auto& stop, std::string& e1) { return sim_prefill(6, link_aborted, stop, e1); },
            [&] { ple_aborts.fetch_add(1); },
            [&](int) {
                abort_calls.fetch_add(1);
                link_aborted.store(true);
            },
            [&](std::string&) {
                ++drain_calls;
                return true;
            },
            err_next);
        check(ok_next && err_next.empty(), "subsequent prompt after coordinated cancel must succeed");
    }
}

void test_coordinated_cancel_wakes_asymmetric_ple_wait() {
    std::atomic<bool> link_aborted{false};
    std::mutex ple_mu;
    std::condition_variable ple_cv;
    bool ple_aborted = false;
    FakeRunner runner;
    std::string err;
    const bool ok = run_tp_prompt_pair(
        [] { return true; },
        [&](auto&& fn) { runner.run(std::forward<decltype(fn)>(fn)); },
        [&] { runner.join(); },
        [&](const auto& stop, std::string& e0) { return sim_prefill(4, link_aborted, stop, e0); },
        [&](const auto& stop, std::string& e1) {
            // Simulate rank 1 having launched an opportunistic async next-chunk PLE wait that ~Run() must join.
            std::thread async_ple([&] {
                std::unique_lock<std::mutex> lk(ple_mu);
                ple_cv.wait(lk, [&] { return ple_aborted; });
            });
            const bool r = sim_prefill(4, link_aborted, stop, e1);
            async_ple.join();
            return r;
        },
        [&] {
            std::lock_guard<std::mutex> lk(ple_mu);
            ple_aborted = true;
            ple_cv.notify_all();
        },
        [&](int) { link_aborted.store(true); },
        [](std::string&) { return true; },
        err);
    check(!ok && err == "cancelled", "asymmetric PLE wait on coordinated cancel must exit cleanly as cancelled");
    check(!link_aborted.load(), "asymmetric PLE wait on coordinated cancel must not abort persistent link");
}

void test_cancel_drain_failure_aborts_link() {
    std::atomic<bool> link_aborted{false};
    int abort_calls = 0;
    FakeRunner runner;
    std::string err;
    const bool ok = run_tp_prompt_pair(
        [] { return true; },
        [&](auto&& fn) { runner.run(std::forward<decltype(fn)>(fn)); },
        [&] { runner.join(); },
        [&](const auto& stop, std::string& e0) { return sim_prefill(4, link_aborted, stop, e0); },
        [&](const auto& stop, std::string& e1) { return sim_prefill(4, link_aborted, stop, e1); },
        [] {},
        [&](int) {
            ++abort_calls;
            link_aborted.store(true);
        },
        [](std::string& de) {
            de = "TP=2 prefill cancel drain: an illegal memory access was encountered";
            return false;
        },
        err);
    check(!ok, "failed cancel drain must return false");
    check(link_aborted.load() && abort_calls >= 1, "failed cancel drain must abort link");
    check(err.find("cancel drain") != std::string::npos, "failed cancel drain must surface drain error");
}

void test_one_sided_failure_aborts_and_wakes_peer() {
    for (int failing_rank : {0, 1}) {
        std::atomic<bool> link_aborted{false};
        std::atomic<int> ple_aborts{0};
        FakeRunner runner;
        std::string err;
        const bool ok = run_tp_prompt_pair(
            [] { return false; },
            [&](auto&& fn) { runner.run(std::forward<decltype(fn)>(fn)); },
            [&] { runner.join(); },
            [&](const auto& stop, std::string& e0) {
                return sim_prefill(6, link_aborted, stop, e0, failing_rank == 0 ? 2 : -1, "rank 0 boom");
            },
            [&](const auto& stop, std::string& e1) {
                return sim_prefill(6, link_aborted, stop, e1, failing_rank == 1 ? 2 : -1, "rank 1 boom");
            },
            [&] { ple_aborts.fetch_add(1); },
            [&](int) { link_aborted.store(true); },
            [](std::string&) { return true; },
            err);
        check(!ok, "one-sided failure must return false");
        check(link_aborted.load(), "one-sided failure must abort persistent link");
        check(ple_aborts.load() >= 1, "one-sided failure must abort ple_share");
        check(err == (failing_rank == 0 ? "rank 0 boom" : "rank 1 boom"),
              "one-sided failure must surface the failing rank's error");
    }
}

void test_rank1_drain_error_during_cancel_not_masked() {
    std::atomic<bool> link_aborted{false};
    FakeRunner runner;
    std::string err;
    const bool ok = run_tp_prompt_pair(
        [] { return true; },
        [&](auto&& fn) { runner.run(std::forward<decltype(fn)>(fn)); },
        [&] { runner.join(); },
        [&](const auto& stop, std::string& e0) { return sim_prefill(4, link_aborted, stop, e0); },
        [&](const auto& stop, std::string& e1) {
            return sim_prefill(4, link_aborted, stop, e1, -1, nullptr, /*fail_on_cancel_drain=*/true);
        },
        [] {},
        [&](int) { link_aborted.store(true); },
        [](std::string&) { return true; },
        err);
    check(!ok, "rank 1 drain error during cancel must return false");
    check(link_aborted.load(), "rank 1 drain error during cancel must abort link");
    check(err == "prefill: cudaErrorIllegalAddress",
          "rank 1 drain error must not be masked as cancelled");
}

}  // namespace

int main() {
    test_coordinated_cancel_and_reuse();
    test_coordinated_cancel_wakes_asymmetric_ple_wait();
    test_cancel_drain_failure_aborts_link();
    test_one_sided_failure_aborts_and_wakes_peer();
    test_rank1_drain_error_during_cancel_not_masked();
    if (fails != 0) {
        std::fprintf(stderr, "tp_prompt_coord_test: %d failure(s)\n", fails);
        return 1;
    }
    return 0;
}
