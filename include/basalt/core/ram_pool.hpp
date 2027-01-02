// include/basalt/core/ram_pool.hpp - the RAM places of a tier that spills to the pack file, shared by its layers: who holds
// each place, which ones a copy still reads, and which one a miss of any layer takes. Free of CUDA so a CPU test can drive it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core::policy {

/// The experts a layer keeps in RAM whatever the other layers miss, unless it started with fewer or routes more a token.
constexpr int kPoolFloor = 16;

/// Places are numbered across the layers. Those of one capacity and pin state are interchangeable, and a miss only takes
/// one of its layer's pin state. One thread uses a pool, the one that runs the tier's lookups.
class RamPool {
public:
    /// Where a place is: the `index`-th of the memory allocated for layer `span`, whichever layer's expert it holds.
    struct Place {
        int32_t span = 0, index = 0;
        uint64_t cap = 0;   ///< the largest expert it takes
        bool pinned = false;
    };

    void open(int n_layers, int n_expert, std::vector<Place> places);
    bool on() const { return !places_.empty(); }
    const Place& at(int32_t place) const { return places_[(size_t) place]; }

    /// `place` holds (layer, expert), or no expert.
    void own(int32_t place, int layer, int expert);
    void vacate(int32_t place);
    /// layer * n_expert + expert, or -1.
    int32_t owner(int32_t place) const { return state_[(size_t) place].owner; }
    /// The places that hold an expert of `layer`.
    int held_by(int layer) const { return held_[(size_t) layer]; }
    /// Each layer's floor: the experts it holds now, at most max(top_k, kPoolFloor).
    void set_floors(int top_k);

    /// A copy reads `place` from hold to release. Both ignore -1, an expert that has no place.
    void hold(int32_t place);
    void release(int32_t place);

    /// The window being decoded keeps the places it uses.
    void next_window() { ++window_; }
    void use(int32_t place) { state_[(size_t) place].window = window_; }

    /// The place an expert of `layer` with `need` bytes takes, or -1. It comes from the smallest capacity that fits and has
    /// one to give: the fewest recent lookups first, then the oldest stamp, then the layer's own, then the layer with the
    /// most places. `stamp` and `looks` are indexed as owner().
    int32_t victim(int layer, uint64_t need, bool pinned, const uint64_t* stamp, const uint16_t* looks, uint64_t now,
                   uint64_t recent_span) const;
    /// The largest capacity victim() can give `layer`, or 0.
    uint64_t widest(int layer, bool pinned) const;

private:
    struct State {
        int32_t owner = -1, holds = 0;
        uint64_t window = 0;
    };
    struct Group {
        uint64_t cap = 0;
        bool pinned = false;
        std::vector<int32_t> places;
    };
    bool evictable(int32_t place, int layer) const;

    int n_expert_ = 1;
    uint64_t window_ = 1;
    std::vector<Place> places_;
    std::vector<State> state_;
    std::vector<Group> groups_;   ///< ascending capacities
    std::vector<int> held_, floor_;
};

}  // namespace basalt::core::policy
