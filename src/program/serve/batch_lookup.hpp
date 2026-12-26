// src/program/serve/batch_lookup.hpp - price neural and copied prefixes in one batch (CPU).
#pragma once

#include "batch_plan.hpp"
#include "basalt/spec/draft_policy.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace basalt::program::serve {

struct LookupOffer {
    int rows;        ///< ordinary plan, replaced only if the batch wins
    double tokens;   ///< expected tokens from that plan
    int limit;       ///< longest eligible copy, zero for none
    double chance;   ///< conditional probability of each next copied token
    std::array<double, basalt::spec::DraftPolicy::kMaxT + 1> prefix{};   ///< neural prefix yields; zero means unavailable
    bool copy = false;
};

/// Compare complete rounds, not individual extensions. Each slot keeps its anchor and at least 1/1.05 of its
/// ordinary rate. A round over 5% longer must improve every slot's rate; none may take over 50% longer.
inline bool plan_lookups(const DraftCost& cost, std::span<LookupOffer> offers, int neural, int cap, size_t first) {
    if (!cost.ready() || std::none_of(offers.begin(), offers.end(), [](const auto& o) { return o.limit > 0; })) return false;
    constexpr size_t max_slots = basalt::kernels::kWindowSegsMax;
    static_assert(basalt::spec::DraftPolicy::kMaxT < 64);
    std::array<uint64_t, max_slots> copies{};
    int rows = 0, most = 0;
    double tokens = 0.0, max_time = 1.5;
    for (size_t i = 0; i < offers.size(); ++i) {
        auto& o = offers[i];
        rows += o.rows;
        tokens += o.tokens;
        o.prefix[o.rows] = std::max(o.prefix[o.rows], o.tokens);
        double kept = 1.0;
        for (int w = 2; w <= o.limit; ++w) {
            kept = 1.0 + o.chance * kept;
            if (kept > o.prefix[w]) {
                o.prefix[w] = kept;
                copies[i] |= uint64_t{1} << w;
            }
        }
        int last = std::max(neural, o.limit);
        while (!o.prefix[last]) --last;
        o.limit = last;
        most += last;
        const double peak = *std::max_element(o.prefix.begin() + 1, o.prefix.begin() + last + 1);
        max_time = std::min(max_time, std::max(1.05, peak / o.tokens));
    }
    const double ordinary = cost.round_ms(rows);
    cap = std::min(cap, most);
    while (cap > rows && cost.round_ms(cap) > max_time * ordinary) --cap;
    // One token per row is an upper bound. The fitted fixed, linear and saturating costs make rows/ms
    // nondecreasing, so a nearly perfect full batch can often skip the search altogether.
    double rate = 1.03 * tokens / ordinary;
    if (cap <= rate * cost.round_ms(cap)) return false;
    const int stride = cap + 1;
    struct Score { double tokens, slowest; };
    std::vector<Score> best(stride);
    std::vector<uint8_t> picks(offers.size() * stride);
    first %= offers.size();
    // One prefix per slot. Work backwards so a slot cannot spend its budget twice. On equal yields give the
    // earlier slot the extra row, rotating the start across rounds. Only reachable totals have a backpointer.
    const auto solve = [&](double floor) {
        best[0] = {0.0, 1.5};
        int low = 0, high = 0;
        for (size_t j = 0; j < offers.size(); ++j) {
            const auto& o = offers[(first + j) % offers.size()];
            int least = 1;
            while (least <= o.limit && o.prefix[least] < floor * o.tokens) ++least;
            if (least > o.limit || low + least > cap) return false;
            const int end = std::min(high + o.limit, cap);
            for (int r = end; r >= low + least; --r) {
                Score winner{-1.0, 0.0};
                for (int w = std::max(least, r - high); w <= std::min(o.limit, r - low); ++w) {
                    const Score prev = best[r - w];
                    const double yield = o.prefix[w];
                    if (prev.tokens < 0.0 || yield < floor * o.tokens || prev.tokens + yield <= winner.tokens) continue;
                    winner = {prev.tokens + yield, std::min(prev.slowest, yield / o.tokens)};
                    picks[j * stride + r] = static_cast<uint8_t>(w);
                }
                best[r] = winner;
            }
            low += least;
            high = end;
        }
        std::fill_n(best.begin(), low, Score{-1.0, 0.0});
        return true;
    };

    std::array<uint8_t, max_slots> winner;
    bool improved = false;
    if (!solve(1.0 / 1.05)) return false;
    for (int r = static_cast<int>(offers.size()); r <= cap; ++r) {
        if (best[r].tokens <= 0.0) continue;
        const double ms = cost.round_ms(r);
        if (best[r].tokens <= rate * ms) continue;
        // As the round grows, each slot's required yield can only rise. The less constrained optimum remains
        // optimal while it keeps pace. Otherwise reprice from this floor, including less greedy, fair allocations.
        const double floor = ms > 1.05 * ordinary ? ms / ordinary : std::max(1.0, ms / ordinary) / 1.05;
        if (best[r].slowest < floor && !solve(floor)) break;
        if (best[r].tokens <= rate * ms) continue;
        rate = best[r].tokens / ms;
        improved = true;
        int left = r;
        for (size_t j = offers.size(); j-- > 0;) {
            const auto width = picks[j * stride + left];
            winner[(first + j) % offers.size()] = width;
            left -= width;
        }
    }
    if (!improved) return false;
    bool copied = false;
    for (size_t i = 0; i < offers.size(); ++i) copied |= (copies[i] >> winner[i]) & 1u;
    if (!copied) return false;
    for (size_t i = 0; i < offers.size(); ++i) {
        offers[i].rows = winner[i];
        offers[i].copy = (copies[i] & (uint64_t{1} << winner[i])) != 0;
    }
    return true;
}

}  // namespace basalt::program::serve
