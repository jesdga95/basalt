// src/models/qwen4exp/serve/tp_prompt_coord.hpp - two-rank TP=2 prompt cancellation barrier and abort/drain handling.
//
// Both ranks check cancellation together at chunk and layer boundaries so neither leaves the other waiting on a link
// rendezvous. A coordinated stop joins both ranks and drains both devices without tripping the link's abort word; any
// one-sided failure or drain error aborts the link so the caller recovers it before the next prompt.
#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>

namespace basalt::models::qwen4exp::serve {

struct TpChunkBarrier {
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    int epoch = 0;
    bool stop = false;
    bool aborted = false;

    bool check(const std::function<bool()>& fn) {
        std::unique_lock<std::mutex> lk(mu);
        if (aborted) return true;
        const int my_ep = epoch;
        if (++arrived == 2) {
            stop = fn ? fn() : false;
            arrived = 0;
            ++epoch;
            cv.notify_all();
            return stop;
        }
        cv.wait(lk, [&] { return aborted || epoch != my_ep; });
        return aborted ? true : stop;
    }

    bool coordinated_stop() {
        std::lock_guard<std::mutex> lk(mu);
        return stop && !aborted;
    }

    void abort() {
        std::lock_guard<std::mutex> lk(mu);
        aborted = true;
        cv.notify_all();
    }
};

// Runs rank 0 on the caller thread and rank 1 through `spawn_r1` / `join_r1`.
// - `stop_fn`: polled once per barrier arrival by the second rank to arrive.
// - `abort_ple`: wakes rank 1 if it is waiting on rank 0's PLE gather.
// - `abort_link(rank)`: signals the TP sync abort word to wake the peer's link waits.
// - `drain_both(err)`: synchronizes both cards after a coordinated cancel so helper streams finish before reuse.
template <class SpawnR1, class JoinR1, class RunR0, class RunR1, class AbortPle, class AbortLink, class DrainBoth>
bool run_tp_prompt_pair(const std::function<bool()>& stop_fn, SpawnR1&& spawn_r1, JoinR1&& join_r1, RunR0&& run_r0,
                        RunR1&& run_r1, AbortPle&& abort_ple, AbortLink&& abort_link, DrainBoth&& drain_both,
                        std::string& e) {
    TpChunkBarrier barrier;
    // Aborting the per-call stack-local PLE share when a coordinated stop fires ensures a rank that already
    // opportunistically launched the next chunk's PLE gather cannot deadlock in ~Run() waiting on the peer.
    auto sync_stop = [&barrier, &stop_fn, &abort_ple] {
        const bool stop = barrier.check(stop_fn);
        if (stop) abort_ple();
        return stop;
    };

    bool ok1 = false;
    std::string e1;
    spawn_r1([&] {
        ok1 = run_r1(sync_stop, e1);
        if (!ok1 && !(barrier.coordinated_stop() && e1 == "cancelled")) {
            abort_ple();
            barrier.abort();
            abort_link(0);
        }
    });

    const bool ok0 = run_r0(sync_stop, e);
    if (!ok0 && !(barrier.coordinated_stop() && e == "cancelled")) {
        abort_ple();
        barrier.abort();
        abort_link(1);
    }
    join_r1();

    if (ok0 && ok1) return true;
    if (!ok0 && !ok1 && barrier.coordinated_stop() && e == "cancelled" && e1 == "cancelled") {
        std::string drain_err;
        if (!drain_both(drain_err)) {
            abort_link(0);
            abort_link(1);
            e = drain_err.empty() ? "TP=2 prefill cancel drain failed" : drain_err;
        }
        return false;
    }
    // Any non-coordinated exit (including a real error on one rank while the other returned "cancelled") aborts the
    // link and surfaces the real error rather than masking it as a clean cancel.
    abort_link(0);
    abort_link(1);
    if (ok0 || (e == "cancelled" && !ok1 && !e1.empty() && e1 != "cancelled"))
        e = e1.empty() ? "TP=2 rank 1 prefill failed" : e1;
    return false;
}

}  // namespace basalt::models::qwen4exp::serve
