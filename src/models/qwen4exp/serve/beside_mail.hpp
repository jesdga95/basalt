// src/models/qwen4exp/serve/beside_mail.hpp - a prompt chunk read beside the windows: its worker thread runs only the
// prompt path's layers; the work that touches state the windows also use (the slot's view, the solo binding, the drafters'
// prompt lane, the read's loan) is posted here and runs on the serving thread between two rounds (beside_service).
#pragma once

#include "basalt/platform/clock.hpp"

#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace basalt::models::qwen4exp::serve {

class BesideMail {
public:
    /// The calling thread is a chunk's worker from now on: run() posts its work until leave().
    void enter() {
        std::lock_guard<std::mutex> g(mu_);
        worker_ = std::this_thread::get_id();
        on_.store(true, std::memory_order_release);
    }
    void leave() {
        std::lock_guard<std::mutex> g(mu_);
        on_.store(false, std::memory_order_release);
        worker_ = std::thread::id{};
    }
    /// A chunk reads beside the windows now (between enter and leave).
    bool on() const { return on_.load(std::memory_order_acquire); }
    /// `fn` on the serving thread: posted and waited for when called on the worker, else run at once.
    void run(const std::function<void()>& fn) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!on_.load(std::memory_order_relaxed) || std::this_thread::get_id() != worker_) {
            lk.unlock();
            fn();
            return;
        }
        job_ = &fn;
        done_ = false;
        cv_.wait(lk, [&] { return done_; });
        if (failure_) std::rethrow_exception(std::exchange(failure_, nullptr));
    }
    /// The serving thread: runs the posted work, if any.
    void service() {
        const std::function<void()>* job = nullptr;
        {
            std::lock_guard<std::mutex> g(mu_);
            job = done_ ? nullptr : job_;
        }
        if (job == nullptr) return;
        // Finish the handoff even on allocation failure. The worker owns the call and unwinds it.
        try {
            (*job)();
        } catch (...) {
            failure_ = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> g(mu_);
            job_ = nullptr;
            done_ = true;
        }
        cv_.notify_all();
    }
    /// The serving thread waits until the worker leaves the prompt path's layers (`busy` false), running its posted work
    /// meanwhile: what moves an expert or the cache's extent waits for it.
    void drain(const std::atomic<bool>& busy) {
        while (busy.load(std::memory_order_acquire)) {
            service();
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> on_{false};
    std::thread::id worker_{};
    const std::function<void()>* job_ = nullptr;
    bool done_ = true;
    std::exception_ptr failure_;
};

}  // namespace basalt::models::qwen4exp::serve
