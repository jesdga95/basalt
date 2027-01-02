// src/core/ram_pool.cpp - see include/basalt/core/ram_pool.hpp.
#include "basalt/core/ram_pool.hpp"
#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <utility>

namespace basalt::core::policy {

void RamPool::open(int n_layers, int n_expert, std::vector<Place> places) {
    n_expert_ = n_expert;
    window_ = 1;
    places_ = std::move(places);
    state_.assign(places_.size(), {});
    held_.assign((size_t) n_layers, 0);
    floor_.assign((size_t) n_layers, 0);
    groups_.clear();
    for (size_t p = 0; p < places_.size(); ++p) {
        const Place& at = places_[p];
        auto g = std::find_if(groups_.begin(), groups_.end(),
                              [&](const Group& x) { return x.cap == at.cap && x.pinned == at.pinned; });
        if (g == groups_.end()) g = groups_.insert(groups_.end(), Group{at.cap, at.pinned, {}});
        g->places.push_back((int32_t) p);
    }
    std::stable_sort(groups_.begin(), groups_.end(), [](const Group& a, const Group& b) { return a.cap < b.cap; });
}

void RamPool::own(int32_t place, int layer, int expert) {
    vacate(place);
    state_[(size_t) place].owner = layer * n_expert_ + expert;
    ++held_[(size_t) layer];
}

void RamPool::vacate(int32_t place) {
    int32_t& owner = state_[(size_t) place].owner;
    if (owner >= 0) --held_[(size_t) (owner / n_expert_)];
    owner = -1;
}

void RamPool::set_floors(int top_k) {
    for (size_t l = 0; l < held_.size(); ++l) floor_[l] = std::min(held_[l], std::max(top_k, kPoolFloor));
}

void RamPool::hold(int32_t place) {
    if (place >= 0) ++state_[(size_t) place].holds;
}

void RamPool::release(int32_t place) {
    if (place >= 0) --state_[(size_t) place].holds;
}

bool RamPool::evictable(int32_t place, int layer) const {
    const State& s = state_[(size_t) place];
    if (s.owner < 0 || s.holds > 0 || s.window == window_) return false;
    const int from = s.owner / n_expert_;
    return from == layer || held_[(size_t) from] > floor_[(size_t) from];
}

int32_t RamPool::victim(int layer, uint64_t need, bool pinned, const uint64_t* stamp, const uint16_t* looks, uint64_t now,
                        uint64_t recent_span) const {
    const auto gives_first = [&](int a, int b) {
        if (a == b || b == layer) return false;
        return a == layer || held_[(size_t) a] > held_[(size_t) b];
    };
    for (const Group& g : groups_) {
        if (g.cap < need || g.pinned != pinned) continue;
        int32_t best = -1;
        uint16_t best_score = 0;
        for (const int32_t p : g.places) {
            if (!evictable(p, layer)) continue;
            const int32_t o = owner(p);
            const uint16_t score = look_score(looks[o], stamp[o], now, recent_span);
            if (best >= 0) {
                const int32_t b = owner(best);
                const bool tied = score == best_score && stamp[o] == stamp[b];
                if (tied ? !gives_first(o / n_expert_, b / n_expert_) : !yields_before(score, stamp[o], best_score, stamp[b]))
                    continue;
            }
            best = p;
            best_score = score;
        }
        if (best >= 0) return best;
    }
    return -1;
}

uint64_t RamPool::widest(int layer, bool pinned) const {
    for (auto g = groups_.rbegin(); g != groups_.rend(); ++g)
        if (g->pinned == pinned &&
            std::any_of(g->places.begin(), g->places.end(), [&](int32_t p) { return evictable(p, layer); }))
            return g->cap;
    return 0;
}

}  // namespace basalt::core::policy
