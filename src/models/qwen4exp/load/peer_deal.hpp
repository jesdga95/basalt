// src/models/qwen4exp/load/peer_deal.hpp - what TierPeers deals its peers from, and each card's pick of the deal: the
// experts the main card does not hold, hottest first, then (with copies) the experts it holds, coldest first, so the
// shared deal gives copies only the room the experts the main card lacks leave.  Pure: the cpu test runs it with the
// shared deal (tests/models/qwen4exp/load/peer_deal_test.cpp).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::engine_local {

using LayerExpert = std::pair<int32_t, int32_t>;

struct PeerDealList {
    std::vector<LayerExpert> experts;   ///< the experts the main card does not hold, hottest first, then the copies
    size_t own = 0;                     ///< experts' first `own` entries: the experts the main card does not hold
};

/// `profile` is every expert, hottest first; `on_main(layer, expert)` says whether the main card holds it.  The copies
/// follow the experts the main card lacks, if any: beside a card that holds every expert the peer holds copies only.
template <class OnMain>
PeerDealList peer_deal_list(const std::vector<LayerExpert>& profile, OnMain&& on_main, bool copies) {
    PeerDealList d;
    for (const LayerExpert& pr : profile)
        if (!on_main(pr.first, pr.second)) d.experts.push_back(pr);
    d.own = d.experts.size();
    if (copies)
        for (auto it = profile.rbegin(); it != profile.rend(); ++it)
            if (on_main(it->first, it->second)) d.experts.push_back(*it);
    return d;
}

/// In the dry run the main card holds a prefix of the ranking. Charge the peer for the remaining
/// slots in order, then for the main card's slots from coldest to hottest, as in peer_deal_list.
inline std::vector<uint64_t> peer_deal_bytes(const std::vector<uint64_t>& ranked, size_t main, bool copies) {
    std::vector<uint64_t> units;
    units.reserve(copies ? ranked.size() : ranked.size() - main);
    units.insert(units.end(), ranked.begin() + main, ranked.end());
    if (copies)
        while (main > 0) units.push_back(ranked[--main]);
    return units;
}

struct PeerPick {
    std::vector<LayerExpert> experts;   ///< what the card fills, in slot order: the deal's, its copies turned round
    int64_t copies = 0;                 ///< how many of them are copies of the main card's experts
};

/// Card `card`'s experts of the deal `owner` (each entry of `d.experts`'s card, -1 none).  The card's experts the main
/// card does not hold are `experts.size() - copies`: what it adds to the experts on the GPUs.  The copies end with the
/// coldest: a prompt stage borrows the card's last slots, and the coldest experts are the ones the RAM copy backs.
inline PeerPick peer_pick(const PeerDealList& d, const std::vector<int>& owner, int card) {
    PeerPick p;
    for (size_t j = 0; j < d.experts.size() && j < owner.size(); ++j)
        if (owner[j] == card) {
            p.experts.push_back(d.experts[j]);
            if (j >= d.own) ++p.copies;
        }
    std::reverse(p.experts.end() - (std::ptrdiff_t) p.copies, p.experts.end());
    return p;
}

}  // namespace basalt::models::qwen4exp::engine_local
