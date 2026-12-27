// src/core/expert_tier_places.cpp - the places of a layer's RAM experts: where each one is, and the free ones that the homes
// leaving a card go to.
#include "basalt/core/expert_tier.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::core {

uint8_t* ExpertTier::place_ptr(int layer, int place) const {
    const uint64_t off = exact_places(layer) ? place_off_[(size_t) layer][(size_t) place]
                                             : (uint64_t) place * s_.layers[(size_t) layer].blob_bytes;
    return ram_[(size_t) layer] + (size_t) off;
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
    return core::policy::swap_sizes_of_ranks(
        homes_, n_expert_, [&](int r) { return blob_bytes_at(layer, ranked(layer, r)); });
}

uint64_t ExpertTier::plan_home_swaps(bool any_per_expert, uint64_t base_ram_bytes, uint64_t swap_ram_room) {
    home_swaps_ = false;
    const bool may_swap =
        any_per_expert && homes_.ram > 0 && homes_.file == 0 && homes_.main > 0 && !split_stage() && !s_.diag_tier_frozen;
    if (!may_swap) return base_ram_bytes;
    uint64_t swap_ram_bytes = base_ram_bytes;
    for (int l = 0; l < n_layers_; ++l)
        if (has_per_expert(l))
            for (const uint64_t b : swap_sizes(l)) swap_ram_bytes += b;
    home_swaps_ = swap_ram_bytes > base_ram_bytes && swap_ram_bytes <= swap_ram_room;
    if (home_swaps_)
        basalt::log::info(s_.area.c_str(), "the main card's homes follow use");
    else if (swap_ram_bytes == base_ram_bytes)
        basalt::log::warn(s_.area.c_str(),
                          "the main card's homes in layers with per-expert sizes stay fixed, which slows decode: "
                          "none has the size of an expert in RAM");
    else
        basalt::log::warn(s_.area.c_str(),
                          "the main card's homes in layers with per-expert sizes stay fixed, which slows decode: "
                          "to follow use they need %.1f GiB of RAM for the other experts, %llu MiB more than there is",
                          (double) swap_ram_bytes / 1073741824.0,
                          (unsigned long long) ((swap_ram_bytes - swap_ram_room + 1048575) / 1048576));
    return home_swaps_ ? swap_ram_bytes : base_ram_bytes;
}

}  // namespace basalt::core
