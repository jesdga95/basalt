// include/basalt/model/beside.hpp - a prompt read beside decode windows: the serving thread and the chunk's worker thread
// share these (session_request_read.cpp read_beside, a model's paced prefill_chunk).
#pragma once

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>

namespace basalt::model {

/// Set while the serving thread runs a round's short serial work (each session's drafts and their reads): a prompt chunk
/// reading beside (on another thread) launches no further layers until it clears, so those small launches find the card
/// free instead of queueing behind the chunk's long blocks. The chunk's bits do not change: the same launches, later.
inline std::atomic<bool>& beside_yield() {
    static std::atomic<bool> yield{false};
    return yield;
}

/// The step budget of a prompt read beside decode windows, in prompt tokens: each step serves every running request's
/// decode rows first, drafts included, then prompt tokens up to the model's step (`ModelSession::beside_step_tokens`,
/// by default kStepTokens). A positive floor keeps concurrent reads making bounded progress even when a wide decode
/// batch equals or exceeds `step`.
constexpr int64_t kStepTokens = 2048;
inline int64_t step_tokens(int rows, int64_t step) {
    if (step <= 0) return 0;
    const int64_t used = rows > 0 ? (int64_t) rows : 0;
    const int64_t floor = std::max<int64_t>(1, step / 4);
    return step - used > floor ? step - used : floor;
}

/// Prefix depth at which global attention KV scans add 1x the base layer-projection cost to a paced slice, and the
/// maximum depth multiplier applied to extreme contexts.
constexpr int64_t kDepthCostScale = 65536;
constexpr int64_t kMaxDepthMultiplier = 16;

/// Effective prompt-token cost of a paced slice covering `slice_layers` of `total_layers` for `rows` chunk tokens
/// starting at KV position `pos`. Scales linearly with `pos` above 0 so deep-context KV scans spend more of the step
/// budget per slice and yield to concurrent decode windows more frequently.
inline int64_t beside_slice_cost(int rows, int slice_layers, int total_layers, int64_t pos = 0) {
    if (rows <= 0 || slice_layers <= 0 || total_layers <= 0) return 0;
    const int64_t n = std::min<int64_t>(slice_layers, total_layers);
    const int64_t base = ((int64_t) rows * n + total_layers - 1) / total_layers;
    if (pos <= 0) return base;
    const int64_t max_pos = kDepthCostScale * (kMaxDepthMultiplier - 1);
    const int64_t depth = std::min<int64_t>(pos, max_pos);
    return (base * (kDepthCostScale + depth) + kDepthCostScale - 1) / kDepthCostScale;
}

/// Bounds on the serving thread's wait between decode rounds while a prompt chunk runs beside them: decode waits at
/// most 2x its baseline round duration, clamped to [kMinWaitUs, kMaxWaitUs], even while token credit remains.
constexpr int64_t kMinWaitUs = 20000;
constexpr int64_t kMaxWaitUs = 80000;

inline int64_t beside_initial_credit(int64_t share, bool window_ready) { return window_ready ? 0 : share; }

inline int64_t beside_credit_cap(int64_t share, int64_t need) {
    const int64_t s = share > 0 ? share : 0;
    const int64_t carry = std::max<int64_t>(need > 0 ? need : 0, s / 4);
    return s + carry;
}

inline int64_t beside_refill(int64_t cur, int64_t share, int64_t need) {
    if (share <= 0) return cur;
    const int64_t cap = beside_credit_cap(share, need);
    if (cur >= cap) return cap;
    return cur > cap - share ? cap : cur + share;
}

inline int64_t beside_wait_budget_us(int64_t baseline_round_us) {
    if (baseline_round_us <= 0) return kMaxWaitUs;
    const int64_t target = baseline_round_us > kMaxWaitUs / 2 ? kMaxWaitUs : baseline_round_us * 2;
    return std::clamp(target, kMinWaitUs, kMaxWaitUs);
}

inline int64_t beside_update_round_us(int64_t baseline_us, int64_t sample_us) {
    if (sample_us <= 0) return baseline_us;
    if (baseline_us <= 0) return sample_us;
    if (sample_us < baseline_us) return (baseline_us + sample_us) / 2;
    return baseline_us + (sample_us - baseline_us) / 8;
}

inline bool beside_should_run_round(int64_t credit, int64_t share, int64_t need, int64_t waited_us,
                                    int64_t wait_budget_us) {
    if (need > 0 && credit < need) return true;
    if (credit <= share / 4) return true;
    return wait_budget_us > 0 && waited_us >= wait_budget_us;
}

inline std::atomic<int64_t>& beside_credit() {
    static std::atomic<int64_t> credit{0};
    return credit;
}
/// Non-zero while the concurrent prompt chunk is blocked waiting for at least this many tokens of credit.
inline std::atomic<int64_t>& beside_need() {
    static std::atomic<int64_t> need{0};
    return need;
}
/// Set while no decode window can run beside the chunk (all slots done, stopped, or failed): the chunk drains unpaced.
inline std::atomic<bool>& beside_unpaced() {
    static std::atomic<bool> unpaced{false};
    return unpaced;
}

/// Refills the step credit after a decode round, capped so unused budget never accumulates across rounds while still
/// allowing heavy slices (`need > share`) to accumulate enough credit to advance.
inline int64_t beside_grant(int64_t share) {
    auto& credit = beside_credit();
    const int64_t need = beside_need().load(std::memory_order_acquire);
    int64_t cur = credit.load(std::memory_order_acquire);
    int64_t next = 0;
    do {
        next = beside_refill(cur, share, need);
    } while (!credit.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire));
    return next;
}

/// A slice of a chunk read beside decode windows: waits while a round's short work runs (beside_yield) or the step's credit
/// holds less than `cost` prompt tokens (beside_need set to `cost` meanwhile), then spends them.
inline void beside_take(int64_t cost) {
    if (cost <= 0) return;
    auto& yield = beside_yield();
    auto& unpaced = beside_unpaced();
    auto& credit = beside_credit();
    auto& need = beside_need();
    for (;;) {
        if (unpaced.load(std::memory_order_acquire)) {
            need.store(0, std::memory_order_release);
            return;
        }
        if (yield.load(std::memory_order_acquire)) {
            need.store(0, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            continue;
        }
        int64_t cur = credit.load(std::memory_order_acquire);
        if (cur >= cost) {
            if (credit.compare_exchange_weak(cur, cur - cost, std::memory_order_acq_rel, std::memory_order_acquire)) {
                need.store(0, std::memory_order_release);
                return;
            }
            continue;
        }
        need.store(cost, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

}  // namespace basalt::model
