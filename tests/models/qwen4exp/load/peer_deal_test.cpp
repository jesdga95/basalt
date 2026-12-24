// tests/models/qwen4exp/load/peer_deal_test.cpp - what a Qwen4-Exp peer is dealt from and each card's pick of the shared
// deal (src/models/qwen4exp/load/peer_deal.hpp with model::deal_experts): the experts the main card lacks lead, the copies
// of its experts follow coldest first and take only the room left, a card's copies are counted apart from the experts it
// adds, and a main card that holds every expert still gets copies dealt (the peer holds copies only).
#include "basalt/model/multi_gpu.hpp"
#include "models/qwen4exp/load/peer_deal.hpp"

#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace {
using basalt::models::qwen4exp::engine_local::LayerExpert;
using basalt::models::qwen4exp::engine_local::PeerDealList;
using basalt::models::qwen4exp::engine_local::peer_deal_list;
using basalt::models::qwen4exp::engine_local::peer_pick;

int failures = 0;

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                               \
        }                                                                             \
    } while (0)

// two layers of four experts, hottest first: (0,0) (1,0) (0,1) (1,1) (0,2) (1,2) (0,3) (1,3)
std::vector<LayerExpert> profile() {
    std::vector<LayerExpert> p;
    for (int32_t e = 0; e < 4; ++e)
        for (int32_t l = 0; l < 2; ++l) p.push_back({l, e});
    return p;
}

// the main card holds the three hottest
bool main_holds(int32_t l, int32_t e) { return (l == 0 && e == 0) || (l == 1 && e == 0) || (l == 0 && e == 1); }

std::vector<uint64_t> unit_bytes(const PeerDealList& d, uint64_t each) { return std::vector<uint64_t>(d.experts.size(), each); }

void own_lead_and_copies_follow_coldest_first() {
    const PeerDealList d = peer_deal_list(profile(), main_holds, true);
    CHECK(d.own == 5);
    const std::vector<LayerExpert> want = {{1, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 3},   // lacks, hottest first
                                           {0, 1}, {1, 0}, {0, 0}};                   // copies, coldest first
    CHECK(d.experts == want);
}

void no_copies_when_exclusive() {
    const PeerDealList d = peer_deal_list(profile(), main_holds, false);
    CHECK(d.own == 5);
    CHECK(d.experts.size() == 5);
}

void copies_alone_when_the_main_card_holds_every_expert() {
    const PeerDealList d = peer_deal_list(profile(), [](int32_t, int32_t) { return true; }, true);
    CHECK(d.own == 0);
    const std::vector<LayerExpert> want = {{1, 3}, {0, 3}, {1, 2}, {0, 2}, {1, 1}, {0, 1}, {1, 0}, {0, 0}};   // coldest first
    CHECK(d.experts == want);
    CHECK(peer_deal_list(profile(), [](int32_t, int32_t) { return true; }, false).experts.empty());   // exclusive: none

    // room for three: the three coldest copies, all of them copies; a card with no room holds nothing
    std::vector<int> owner = basalt::model::deal_experts(unit_bytes(d, 10), {30}, {1.0});
    auto pick = peer_pick(d, owner, 0);
    CHECK(pick.experts.size() == 3 && pick.copies == 3);
    owner = basalt::model::deal_experts(unit_bytes(d, 10), {5}, {1.0});
    CHECK(peer_pick(d, owner, 0).experts.empty());
}

void copies_take_only_the_room_left() {
    const PeerDealList d = peer_deal_list(profile(), main_holds, true);
    // room for seven experts: the five the main card lacks, then the two coldest copies
    std::vector<int> owner = basalt::model::deal_experts(unit_bytes(d, 10), {70}, {1.0});
    CHECK(owner.size() == d.experts.size());
    for (size_t j = 0; j < d.own; ++j) CHECK(owner[j] == 0);
    CHECK(owner[5] == 0 && owner[6] == 0 && owner[7] == -1);
    auto pick = peer_pick(d, owner, 0);
    CHECK(pick.experts.size() == 7);
    CHECK(pick.copies == 2);
    CHECK((int64_t) pick.experts.size() - pick.copies == (int64_t) d.own);   // what the card adds to the GPUs' experts

    // room for three: the hottest the main card lacks, no copy before every one of those is dealt
    owner = basalt::model::deal_experts(unit_bytes(d, 10), {30}, {1.0});
    pick = peer_pick(d, owner, 0);
    CHECK(pick.experts.size() == 3);
    CHECK(pick.copies == 0);
    const std::vector<LayerExpert> hottest = {{1, 1}, {0, 2}, {1, 2}};
    CHECK(pick.experts == hottest);
}

// Compare the dry run's per-slot costs to the loader's picks, including the reverse order of copies.
void ranked_bytes_match_the_deal() {
    const std::vector<LayerExpert> ranked{{1, 0}, {1, 1}, {0, 0}, {1, 2}, {0, 1}};
    const auto bytes = [](LayerExpert pr) -> uint64_t { return pr.first ? 512 : 256; };
    std::vector<uint64_t> sizes;
    for (const auto& pr : ranked) sizes.push_back(bytes(pr));
    for (size_t main = 0; main <= ranked.size(); ++main) {
        const std::set<LayerExpert> held(ranked.begin(), ranked.begin() + main);
        for (bool copies : {false, true}) {
            const auto d = peer_deal_list(ranked, [&](int32_t l, int32_t e) { return held.count({l, e}); }, copies);
            std::vector<uint64_t> want;
            for (const auto& pr : d.experts) want.push_back(bytes(pr));
            CHECK(basalt::models::qwen4exp::engine_local::peer_deal_bytes(sizes, main, copies) == want);
        }
    }
}

void each_card_counts_its_own_copies() {
    const PeerDealList d = peer_deal_list(profile(), main_holds, true);
    const std::vector<int> owner = basalt::model::deal_experts(unit_bytes(d, 10), {40, 40}, {0.5, 0.5});
    auto a = peer_pick(d, owner, 0), b = peer_pick(d, owner, 1);
    CHECK(a.experts.size() + b.experts.size() == d.experts.size());   // every expert dealt once
    CHECK(a.copies + b.copies == (int64_t) (d.experts.size() - d.own));
    CHECK((int64_t) (a.experts.size() + b.experts.size()) - a.copies - b.copies == (int64_t) d.own);
    std::set<LayerExpert> seen(a.experts.begin(), a.experts.end());
    for (const auto& x : b.experts) CHECK(seen.insert(x).second);   // no expert on both peers
    CHECK(peer_pick(d, owner, 2).experts.empty());
}

}  // namespace

int main() {
    own_lead_and_copies_follow_coldest_first();
    no_copies_when_exclusive();
    copies_alone_when_the_main_card_holds_every_expert();
    copies_take_only_the_room_left();
    each_card_counts_its_own_copies();
    ranked_bytes_match_the_deal();
    if (failures) {
        std::fprintf(stderr, "peer_deal_test: %d check(s) failed\n", failures);
        return 1;
    }
    std::printf("peer_deal_test: ok\n");
    return 0;
}
