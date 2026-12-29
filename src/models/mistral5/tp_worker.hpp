// src/models/mistral5/tp_worker.hpp - dedicated CUDA Rank 1 worker thread and 2-rank launch barrier for Mistral 5 TP=2.
//
// All CUDA operations on dev1 (allocations, table uploads, graph capture/launch, promotion copy waits, sync) execute on
// TpWorker's persistent thread so dev1's CUDA context stays pinned to one thread and Rank 0 / Rank 1 launch in parallel.
#pragma once

#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace basalt::models::mistral5 {

class TpWorker {
public:
    TpWorker() = default;
    ~TpWorker() { stop(); }
    TpWorker(const TpWorker&) = delete;
    TpWorker& operator=(const TpWorker&) = delete;

    bool start_thread(int dev, std::string& err) {
        stop();
        dev_ = dev;
        stop_a_.store(false, std::memory_order_relaxed);
        has_job_a_.store(false, std::memory_order_relaxed);
        busy_a_.store(false, std::memory_order_relaxed);
        sleeping_.store(false, std::memory_order_relaxed);
        join_sleeping_.store(false, std::memory_order_relaxed);
        std::mutex init_mu;
        std::condition_variable init_cv;
        bool init_done = false;
        cudaError_t init_err = cudaSuccess;
        th_ = std::thread([this, &init_mu, &init_cv, &init_done, &init_err] {
            const cudaError_t ce = cudaSetDevice(dev_);
            {
                std::lock_guard<std::mutex> lk(init_mu);
                init_err = ce;
                init_done = true;
            }
            init_cv.notify_one();
            if (ce != cudaSuccess) return;
            constexpr auto kSpin = std::chrono::microseconds(200);
            auto last_busy = std::chrono::steady_clock::now();
            uint32_t spins = 0;
            for (;;) {
                if (!has_job_a_.load(std::memory_order_acquire)) {
                    if (stop_a_.load(std::memory_order_acquire)) return;
                    basalt::platform::cpu_relax();
                    if ((++spins & 63u) != 0) continue;
                    if (std::chrono::steady_clock::now() - last_busy < kSpin) continue;
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.store(true, std::memory_order_seq_cst);
                    cv_.wait(lk, [this] {
                        return has_job_a_.load(std::memory_order_seq_cst) || stop_a_.load(std::memory_order_seq_cst);
                    });
                    sleeping_.store(false, std::memory_order_seq_cst);
                    if (!has_job_a_.load(std::memory_order_acquire)) {
                        if (stop_a_.load(std::memory_order_acquire)) return;
                        continue;
                    }
                }
                std::function<void()> fn = std::move(job_);
                has_job_a_.store(false, std::memory_order_release);
                std::exception_ptr exc;
                if (fn) {
                    try {
                        fn();
                    } catch (...) {
                        exc = std::current_exception();
                    }
                }
                job_exc_ = exc;
                busy_a_.store(false, std::memory_order_seq_cst);
                if (join_sleeping_.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lk(mu_);
                    done_cv_.notify_all();
                }
                last_busy = std::chrono::steady_clock::now();
                spins = 0;
            }
        });
        std::unique_lock<std::mutex> lk(init_mu);
        init_cv.wait(lk, [&] { return init_done; });
        if (init_err != cudaSuccess) {
            if (th_.joinable()) th_.join();
            err = std::string("tensor-mode worker cudaSetDevice(") + std::to_string(dev) +
                  ") failed: " + cudaGetErrorString(init_err);
            return false;
        }
        return true;
    }

    void stop() noexcept {
        if (!th_.joinable()) return;
        wait_not_busy();
        job_exc_ = nullptr;
        stop_a_.store(true, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_one();
        }
        th_.join();
    }

    int device() const { return dev_; }
    bool active() const { return th_.joinable(); }

    void launch(std::function<void()> fn) {
        wait_not_busy();
        job_ = std::move(fn);
        busy_a_.store(true, std::memory_order_relaxed);
        has_job_a_.store(true, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_one();
        }
    }

    void join() {
        wait_not_busy();
        std::exception_ptr exc = std::move(job_exc_);
        job_exc_ = nullptr;
        if (exc) std::rethrow_exception(exc);
    }

    void run(std::function<void()> fn) {
        launch(std::move(fn));
        join();
    }

    template <class F0, class F1>
    void run_pair(F0&& f0, F1&& f1) {
        launch(std::forward<F1>(f1));
        try {
            f0();
        } catch (...) {
            try { join(); } catch (...) {}
            throw;
        }
        join();
    }

private:
    void wait_not_busy() noexcept {
        if (!busy_a_.load(std::memory_order_acquire)) return;
        constexpr auto kSpin = std::chrono::microseconds(200);
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        while (busy_a_.load(std::memory_order_acquire)) {
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            if (std::chrono::steady_clock::now() - t0 < kSpin) continue;
            std::unique_lock<std::mutex> lk(mu_);
            join_sleeping_.store(true, std::memory_order_seq_cst);
            done_cv_.wait(lk, [this] { return !busy_a_.load(std::memory_order_seq_cst); });
            join_sleeping_.store(false, std::memory_order_seq_cst);
            break;
        }
    }

    int dev_ = -1;
    std::thread th_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::function<void()> job_;
    std::exception_ptr job_exc_;
    alignas(64) std::atomic<bool> has_job_a_{false};
    alignas(64) std::atomic<bool> busy_a_{false};
    alignas(64) std::atomic<bool> stop_a_{false};
    alignas(64) std::atomic<bool> sleeping_{false};
    alignas(64) std::atomic<bool> join_sleeping_{false};
};

/// Two-rank low-latency host barrier placed right before paired GPU graph/window launches so neither rank
/// spins inside its first GPU all-reduce while the peer is still doing host preparation.
struct TpLaunchGate {
    alignas(64) std::atomic<uint64_t> rank_ep[2] = {{0}, {0}};
    alignas(64) std::atomic<uint32_t> aborted{0};
    uint64_t host_ep[2] = {0, 0};

    bool arrive(int rank) {
        const uint64_t ep = ++host_ep[rank];
        rank_ep[rank].store(ep, std::memory_order_release);
        const int peer = 1 - rank;
        while (rank_ep[peer].load(std::memory_order_acquire) < ep) {
            if (aborted.load(std::memory_order_acquire) != 0u) return false;
            platform::cpu_relax();
        }
        return aborted.load(std::memory_order_acquire) == 0u;
    }

    void abort() { aborted.store(1u, std::memory_order_release); }

    void reset() {
        rank_ep[0].store(0, std::memory_order_relaxed);
        rank_ep[1].store(0, std::memory_order_relaxed);
        host_ep[0] = host_ep[1] = 0;
        aborted.store(0u, std::memory_order_release);
    }
};

}  // namespace basalt::models::mistral5
