// src/program/serve/split_pipe.hpp - the split pipeline's worker (batch_round.cpp): one microbatch's second half on card 1 beside the next one's first on card 0.
#pragma once

#include "slot_window.hpp"
#include "state.hpp"

#include "basalt/model/batch_driver.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::program::serve {

// One microbatch in flight across a 2-card split pipeline: card 0 has finished decode_batch_stage0, and the
// background worker runs decode_batch_stage1 on card 1 concurrently with the other microbatch's card-0 work.
struct SplitPipeJob {
    std::vector<int> slots;
    std::vector<SlotWin> wins;
    std::vector<basalt::model::ModelSession*> ss;
    std::vector<basalt::model::DecodeRequest> rq;
    Clock::time_point t0{};
    int rows = 0;
    int spec_cap = 0;
    int per_slot_cap = 0;
    int n_act = 0;
    int share = 0;   // the slots that share the job's rows (pipeline_share_slots): its drafts' cap, not n_act
    bool confident = false;
    basalt::model::Result res{};
    double ms = 0.0;   // lab: its second half
};

inline void rebind_win_ptrs(SlotWin& w) {
    w.d.tokens = w.win.data();
    if (w.reading) {
        w.d.row_tokens = nullptr;
        w.d.next_token = w.headless ? nullptr : &w.out[(size_t) w.T - 1];
    } else if (w.T > 1) {
        w.d.row_tokens = w.out.data();
        w.d.next_token = nullptr;
    } else {
        w.d.row_tokens = nullptr;
        w.d.next_token = w.out.data();
    }
    w.d.history = w.history.empty() ? nullptr : w.history.data();
    if (w.d.tree_accepted != nullptr) w.d.tree_accepted = &w.tree_acc;
    if (w.d.most_accepted != nullptr) w.d.most_accepted = &w.most_acc;
}

struct Runtime::SplitPipe {
    std::mutex mu;
    std::condition_variable cv;
    std::thread worker;
    bool stop = false;
    bool pending = false;
    bool done = false;
    std::unique_ptr<SplitPipeJob> cur;

    ~SplitPipe() { shutdown(); }

    bool has_inflight() const { return cur != nullptr; }

    bool slot_inflight(int b) const {
        if (!cur) return false;
        return std::find(cur->slots.begin(), cur->slots.end(), b) != cur->slots.end();
    }

    void ensure_worker() {
        if (worker.joinable()) return;
        stop = false;
        worker = std::thread([this] {
            for (;;) {
                SplitPipeJob* job = nullptr;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return pending || stop; });
                    if (stop && !pending) return;
                    pending = false;
                    job = cur.get();
                }
                const Clock::time_point t0 = Clock::now();
                job->res = job->ss[0]->decode_batch_stage1(job->ss.data(), job->rq.data(), (int) job->ss.size());
                job->ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    done = true;
                }
                cv.notify_one();
            }
        });
    }

    void launch(std::unique_ptr<SplitPipeJob> job) {
        ensure_worker();
        {
            std::lock_guard<std::mutex> lk(mu);
            cur = std::move(job);
            done = false;
            pending = true;
        }
        cv.notify_one();
    }

    std::unique_ptr<SplitPipeJob> wait_stage1() {
        std::unique_ptr<SplitPipeJob> out;
        {
            std::unique_lock<std::mutex> lk(mu);
            if (!cur) return nullptr;
            cv.wait(lk, [this] { return done; });
            out = std::move(cur);
            done = false;
        }
        return out;
    }

    void shutdown() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        worker.join();
    }
};

}  // namespace basalt::program::serve
