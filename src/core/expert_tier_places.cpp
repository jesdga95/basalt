// src/core/expert_tier_places.cpp - the places of a layer's RAM experts: where each one is, and the free ones that the homes
// leaving a card go to.
#include "basalt/core/expert_tier.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::core {

uint8_t* ExpertTier::place_ptr(int layer, int place) const {
    const uint64_t off = exact_places(layer) ? place_off_[(size_t) layer][(size_t) place]
                                             : (uint64_t) place * s_.layers[(size_t) layer].blob_bytes;
    return ram_[(size_t) layer] + (size_t) off;
}

const uint8_t* ExpertTier::pinned_device(int layer, int e) const {
    const uint8_t* at = (size_t) layer < ram_device_.size() ? ram_device_[(size_t) layer] : nullptr;
    const uint8_t* blob = at ? pinned_blob(layer, e) : nullptr;
    return blob ? at + (blob - ram_[(size_t) layer]) : nullptr;
}

uint64_t ExpertTier::held_bytes(int layer) const {
    if (!exact_places(layer)) return s_.layers[(size_t) layer].blob_bytes * (uint64_t) cover_;
    uint64_t n = 0;
    for (int e = 0; e < n_expert_; ++e)
        if (pinned(layer, e)) n += blob_bytes_at(layer, e);
    return n;
}

uint64_t ExpertTier::ram_span(int layer) const {
    return exact_places(layer) ? place_off_[(size_t) layer].back()
                               : s_.layers[(size_t) layer].blob_bytes * (uint64_t) (cover_ + (ram_moves() ? 1 : 0));
}

int32_t ExpertTier::free_place(int layer, uint64_t bytes) const {
    for (const int32_t p : free_places_[(size_t) layer]) {
        if (!exact_places(layer)) return p;
        const std::vector<uint64_t>& off = place_off_[(size_t) layer];
        if (off[(size_t) p + 1] - off[(size_t) p] == bytes) return p;
    }
    return -1;
}

int32_t ExpertTier::take_place(int layer, uint64_t bytes) {
    const int32_t p = free_place(layer, bytes);
    std::erase(free_places_[(size_t) layer], p);
    return p;
}

std::vector<uint64_t> ExpertTier::swap_sizes(int layer) const {
    std::vector<uint64_t> homes, both;
    for (int r = 0; r < homes_.main; ++r) homes.push_back(blob_bytes_at(layer, ranked(layer, r)));
    for (int r = homes_.main; r < homes_.main + homes_.ram; ++r) {
        const uint64_t b = blob_bytes_at(layer, ranked(layer, r));
        if (std::find(homes.begin(), homes.end(), b) != homes.end() && std::find(both.begin(), both.end(), b) == both.end())
            both.push_back(b);
    }
    return both;
}

}  // namespace basalt::core
