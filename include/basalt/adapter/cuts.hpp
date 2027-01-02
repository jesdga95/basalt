// include/basalt/adapter/cuts.hpp - a layer cut over cards, as the adapter bank sees it: which device runs which
// layers, and which card holds the places outside the layers. Pure host logic, no device: the bank's per-card upload
// and its tests both go through here, so a cut is checked once and the upload follows it exactly.
#pragma once

#include "basalt/adapter/adapter.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::adapter {

/// One card's part of a layer cut: layers [first, last) run on `device`. `first == last` is an empty cut: the card
/// runs no layer, and uploading for it is a no-op (it still takes a non-layer place if it is a boundary card).
struct CardRange {
    int device = 0;
    int64_t first = 0;
    int64_t last = 0;
};

/// Whether `cuts` tile [0, n_layers) in order: the first cut starts at 0, each next starts where the previous ended,
/// the last ends at n_layers, and no cut runs backwards. Empty cuts are allowed. False with a line naming the cut.
inline bool validate_cuts(const std::vector<CardRange>& cuts, int64_t n_layers, std::string& err) {
    if (cuts.empty()) {
        err = "adapters: a cut over no cards holds no layer";
        return false;
    }
    if (n_layers < 0) {
        err = "adapters: a cut over a negative number of layers";
        return false;
    }
    int64_t expect = 0;
    for (size_t c = 0; c < cuts.size(); ++c) {
        const CardRange& cut = cuts[c];
        if (cut.first < 0 || cut.last < cut.first || cut.last > n_layers) {
            err = "adapters: cut " + std::to_string(c) + " runs layers [" + std::to_string(cut.first) + ", " +
                  std::to_string(cut.last) + ") of " + std::to_string(n_layers);
            return false;
        }
        if (cut.first != expect) {
            err = "adapters: cut " + std::to_string(c) + " starts at layer " + std::to_string(cut.first) +
                  ", not where cut " + std::to_string(c - 1) + " ended (" + std::to_string(expect) + ")";
            return false;
        }
        expect = cut.last;
    }
    if (expect != n_layers) {
        err = "adapters: the cuts end at layer " + std::to_string(expect) + ", not " + std::to_string(n_layers);
        return false;
    }
    return true;
}

/// Whether `place` belongs on `card` of `cards` cards running layers [first, last): a layer's places on the card that
/// runs the layer, and only there; the embedding on card 0, and any other place outside the layers (a head) on the
/// last card. A non-layer place is never on an interior card, so every place is held exactly once across the cut.
inline bool place_on_card(const Place& place, int card, int cards, int64_t first, int64_t last) {
    if (cards <= 0 || card < 0 || card >= cards) return false;
    if (place.layer >= 0) return place.layer >= first && place.layer < last;
    return place.kind == Place::Kind::Embedding ? card == 0 : card == cards - 1;
}

}  // namespace basalt::adapter
