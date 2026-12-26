// src/program/serve/batch_lookup.hpp - price whole lookup windows in one batch (CPU).
#pragma once

#include "batch_plan.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace basalt::program::serve {

struct LookupOffer {
    int rows;        ///< ordinary share, replaced only if a lookup wins
    double tokens;   ///< expected tokens from that share
    int limit;       ///< largest eligible lookup, zero for none
    double chance;   ///< chance of keeping each next copied token
};

/// Maximise expected tokens per millisecond without taking rows from any ordinary window. A mixed plan can add
/// up to 5% to round time; beyond that every slot must improve its own rate and the round can grow at most 50%.
inline void plan_lookups(const DraftCost& cost, std::span<LookupOffer> offers, int neural, int cap, size_t first) {
    if (!cost.ready()) return;
    const int twice = 2 * neural, four = 4 * neural;
    int rows = 0, extra = 0, least = cap;
    double tokens = 0.0;
    for (const auto& o : offers) {
        rows += o.rows;
        tokens += o.tokens;
        if (o.limit >= twice) {
            extra += (o.limit >= four ? four : twice) - o.rows;
            least = std::min(least, twice - o.rows);
        }
    }
    const int room = std::min(extra, cap - rows);
    if (room < least) return;

    constexpr size_t max_slots = basalt::kernels::kWindowSegsMax;
    static_assert(max_slots <= 64);
    const double ordinary = cost.round_ms(rows);
    const int all = twice * static_cast<int>(offers.size());
    const bool can_share = all <= cap && cost.round_ms(all) <= 1.5 * ordinary &&
                           std::all_of(offers.begin(), offers.end(), [=](const auto& o) { return o.limit >= twice; });
    int cheap = 0;
    if (cost.round_ms(rows + least) <= 1.05 * ordinary) {
        cheap = least;
        while (cheap < room && cost.round_ms(rows + cheap + 1) <= 1.05 * ordinary) ++cheap;
    }
    if (!cheap && !can_share) return;

    struct Plan {
        double gain = -1.0;   // unreachable
        uint64_t wide = 0, longest = 0;
    } winner;
    double rate = 1.03 * tokens / ordinary;   // the ordinary lookup policy's rate margin
    const auto price = [&](Plan p, double ms) {
        const double candidate = (tokens + p.gain) / ms;
        if (candidate > rate) {
            rate = candidate;
            winner = p;
        }
    };
    std::vector<Plan> plans;
    if (cheap) {
        plans.resize(static_cast<size_t>(cheap) + 1);
        plans[0].gain = 0.0;
    }
    struct Trial { size_t slot; double short_tokens, long_tokens; };
    std::array<Trial, max_slots> trials;
    int reach = 0;
    first %= offers.size();
    for (size_t j = 0; j < offers.size(); ++j) {
        const size_t i = (first + j) % offers.size();
        const auto& o = offers[i];
        const int limit = std::min(o.limit, (can_share ? room : cheap) + o.rows);
        if (limit < twice) continue;
        const uint64_t bit = uint64_t{1} << i;
        double short_tokens = 1.0;
        for (int w = 1; w < twice; ++w) short_tokens = 1.0 + o.chance * short_tokens;
        double long_tokens = short_tokens;
        if (limit >= four)
            for (int w = twice; w < four; ++w) long_tokens = 1.0 + o.chance * long_tokens;
        if (can_share) trials[j] = {i, short_tokens, long_tokens};
        // Walk backwards so neither width can extend this same slot again. Strict improvement preserves rotating ties.
        for (int r = std::min(reach, cheap - (twice - o.rows)); r >= 0; --r) {
            const auto& base = plans[static_cast<size_t>(r)];
            if (base.gain < 0.0) continue;
            const auto consider = [&](int width, double kept) {
                const int next = r + (width - o.rows);
                if (next > cheap || kept <= o.tokens) return;
                auto& best = plans[static_cast<size_t>(next)];
                const double gain = base.gain + (kept - o.tokens);
                if (gain <= best.gain) return;
                best = {gain, base.wide | bit, base.longest | (width == four ? bit : 0)};
                reach = std::max(reach, next);
            };
            consider(twice, short_tokens);
            if (limit >= four) consider(four, long_tokens);
        }
    }

    for (int r = 1; r <= reach; ++r) {
        const auto& p = plans[static_cast<size_t>(r)];
        if (p.gain > 0.0) price(p, cost.round_ms(rows + r));
    }

    if (can_share && cheap < room) {
        // In a longer round every slot doubles. Each further upgrade costs the same number of rows. Give them
        // first to slots that need one to keep pace, then in descending gain order. A veto after maximising
        // total gain alone could discard a fair allocation of exactly the same size.
        const auto active = std::span(trials).first(offers.size());
        std::sort(active.begin(), active.end(), [&](const Trial& a, const Trial& b) {
            const double ga = a.long_tokens - a.short_tokens, gb = b.long_tokens - b.short_tokens;
            if (ga != gb) return ga > gb;
            return (a.slot + offers.size() - first) % offers.size() < (b.slot + offers.size() - first) % offers.size();
        });
        for (int total = all; total <= rows + room; total += twice) {
            if (total <= rows + cheap) continue;
            const double ms = cost.round_ms(total);
            if (ms > 1.5 * ordinary) break;
            Plan p{0.0};
            int left = (total - all) / twice;
            for (const auto& t : active) {
                const double needed = offers[t.slot].tokens * ms / ordinary;
                if (t.long_tokens < needed) {
                    left = -1;
                    break;
                }
                const uint64_t bit = uint64_t{1} << t.slot;
                p.wide |= bit;
                p.gain += t.short_tokens - offers[t.slot].tokens;
                if (t.short_tokens < needed) {
                    p.longest |= bit;
                    p.gain += t.long_tokens - t.short_tokens;
                    --left;
                }
            }
            if (left < 0) continue;
            for (const auto& t : active) {
                if (!left) break;
                const uint64_t bit = uint64_t{1} << t.slot;
                if ((p.longest & bit) || offers[t.slot].limit < four) continue;
                p.longest |= bit;
                p.gain += t.long_tokens - t.short_tokens;
                --left;
            }
            if (!left) price(p, ms);
        }
    }
    if (!winner.wide) return;
    for (size_t i = 0; i < offers.size(); ++i) {
        const uint64_t bit = uint64_t{1} << i;
        if (winner.wide & bit) offers[i].rows = winner.longest & bit ? four : twice;
    }
}

}  // namespace basalt::program::serve
