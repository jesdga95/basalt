// include/basalt/core/mongrelkv_parallel.hpp - Exception-safe RAII JoinAll thread pool for host-side
// MongrelKV packing and layout transforms (inline fast path for <= 1 item or nested worker calls).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

namespace detail {
inline thread_local bool g_mongrelkv_in_worker = false;

struct WorkerScopeGuard {
    bool prev;
    WorkerScopeGuard() : prev(g_mongrelkv_in_worker) { g_mongrelkv_in_worker = true; }
    ~WorkerScopeGuard() { g_mongrelkv_in_worker = prev; }
};
}  // namespace detail

/// Runs `fn(size_t idx, std::string& local_err) -> bool` for idx in [0, count).
/// - Inline fast path when count <= 1, max_threads <= 1, or already inside a parallel worker (prevents oversubscription).
/// - RAII JoinAll guarantees every spawned std::thread is joined on all return/exception paths (never std::terminate).
/// - Captures the first error message (or exception) deterministically and short-circuits remaining work.
template <typename Fn>
inline bool mongrelkv_parallel_for(size_t count, size_t max_threads, Fn&& fn, std::string& err) {
    if (count == 0u) return true;
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    const size_t cap = max_threads > 0u ? std::min<size_t>(max_threads, static_cast<size_t>(hw))
                                        : static_cast<size_t>(hw);
    const size_t n_threads = std::min<size_t>({count, cap, static_cast<size_t>(16u)});
    if (n_threads <= 1u || count <= 1u || detail::g_mongrelkv_in_worker) {
        for (size_t i = 0u; i < count; ++i) {
            if (!fn(i, err)) return false;
        }
        return true;
    }

    std::atomic<size_t> next{0u};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_err;

    auto record_err = [&](std::string&& msg) {
        bool expected = false;
        if (failed.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lk(err_mu);
            first_err = msg.empty() ? "mongrelkv: parallel worker failed" : std::move(msg);
        }
    };

    auto worker = [&]() {
        detail::WorkerScopeGuard guard;
        std::string local_err;
        try {
            while (!failed.load(std::memory_order_acquire)) {
                const size_t idx = next.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= count) break;
                local_err.clear();
                if (!fn(idx, local_err)) {
                    record_err(std::move(local_err));
                    break;
                }
            }
        } catch (const std::exception& ex) {
            record_err(std::string("mongrelkv: worker exception: ") + ex.what());
        } catch (...) {
            record_err("mongrelkv: unknown worker exception");
        }
    };

    struct JoinAll {
        std::vector<std::thread> threads;
        ~JoinAll() {
            for (std::thread& t : threads) {
                if (t.joinable()) t.join();
            }
        }
    } pool;

    pool.threads.reserve(n_threads - 1u);
    for (size_t t = 0u; t + 1u < n_threads; ++t) {
        try {
            pool.threads.emplace_back(worker);
        } catch (...) {
            // Fall back to executing remaining work on already-spawned threads + calling thread.
            break;
        }
    }

    // Calling thread acts as worker 0 so spawning 1 fewer thread avoids extra context-switch overhead.
    worker();

    // Explicit join before inspecting shared failure state (JoinAll also guarantees join on unwind).
    for (std::thread& t : pool.threads) {
        if (t.joinable()) t.join();
    }

    if (failed.load(std::memory_order_acquire)) {
        err = std::move(first_err);
        return false;
    }
    return true;
}

}  // namespace basalt::core
