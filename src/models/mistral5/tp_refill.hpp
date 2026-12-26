// src/models/mistral5/tp_refill.hpp - which routed experts the cards hold after a tensor-mode prompt, from the prompt's own
// choices (no GPU types, so a CPU test can read it).
//
// A window's misses are learned a window late and a few at a time; a prompt has already chosen thousands of experts from
// the same text.  Its choices rank the experts that fill the slots it borrowed, replace the residents it clearly wanted
// less, and enter the counts the windows' own admissions compare.  Placement only: which experts a row uses, and their
// weights, stay the router's.
#pragma once

#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::mistral5 {

/// One layer as the refill sees it, each array [n_expert].
struct RefillLayer {
    int n_expert = 0;
    const uint8_t* owner = nullptr;     ///< the card that holds an expert (0 or 1); anything else: in RAM only
    const int32_t* picks = nullptr;     ///< the prompt rows that chose it
    const uint16_t* looks = nullptr;    ///< the windows' lookups before the prompt
    const int32_t* ranked = nullptr;    ///< the experts by the profile, hottest first (null: natural order)
    int empty[2] = {0, 0};              ///< the card's empty slots
};

/// An expert to copy to `card`: into an empty slot, or into the slot of `victim`, a resident of that card.
struct RefillMove {
    int expert = -1, card = 0, victim = -1;
};

/// The prompt rows a layer's picks came from.
inline int64_t refill_rows(const int32_t* picks, int n_expert, int top_k) {
    int64_t n = 0;
    for (int e = 0; e < n_expert; ++e) n += picks[e];
    return n / std::max(top_k, 1);
}

/// The copies that settle a layer: the experts in RAM by picks (then lookups, then the profile) into every empty slot, the
/// i-th on card_of(i) while it has room, then into the slots of the least picked residents while the newcomer leads by
/// `margin` picks per `period` rows, the lead a window's promotion needs.
template <class CardOf>
std::vector<RefillMove> plan_refill(const RefillLayer& l, int64_t rows, int margin, int period, CardOf&& card_of) {
    std::vector<int32_t> in_ram, held;
    for (int r = 0; r < l.n_expert; ++r) {
        const int32_t e = l.ranked ? l.ranked[r] : r;
        (l.owner[e] <= 1 ? held : in_ram).push_back(e);
    }
    const auto hotter = [&](int32_t a, int32_t b) {
        return l.picks[a] != l.picks[b] ? l.picks[a] > l.picks[b] : l.looks[a] > l.looks[b];
    };
    std::stable_sort(in_ram.begin(), in_ram.end(), hotter);
    std::stable_sort(held.begin(), held.end(), hotter);
    std::vector<RefillMove> moves;
    int room[2] = {l.empty[0], l.empty[1]};
    size_t next = 0;
    for (; next < in_ram.size() && room[0] + room[1] > 0; ++next) {
        int card = card_of((int) next);
        if (room[card] <= 0) card = 1 - card;
        --room[card];
        moves.push_back({in_ram[next], card, -1});
    }
    const int64_t lead = std::max<int64_t>((int64_t) margin * rows, period);   // in picks x period: one pick at least
    for (size_t v = held.size(); v-- > 0 && next < in_ram.size(); ++next) {
        const int32_t e = in_ram[next], x = held[v];
        if (((int64_t) l.picks[e] - l.picks[x]) * period < lead) break;
        moves.push_back({e, l.owner[x], x});
    }
    return moves;
}

/// An expert's lookups once the prompt's `rows` rows count like the windows' do: halved every `period` rows, plus its picks
/// per `period` rows.
inline uint16_t refill_looks(uint16_t looks, int64_t picks, int64_t rows, int period) {
    const int halvings = (int) std::min<int64_t>(rows / period, 15);
    const int64_t learned = (picks * period + rows / 2) / std::max<int64_t>(rows, 1);
    return (uint16_t) std::min<int64_t>((looks >> halvings) + learned, core::policy::kLookCap);
}

}  // namespace basalt::models::mistral5
