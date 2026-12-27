// tests/adapter/cuts_test.cpp - a layer cut over cards, as the adapter bank sees it: the cuts tile the layers, every
// place lands on exactly one card, the embedding on card 0 and a head on the last, and an empty cut takes no layer.
// No device: the bank's per-card upload follows these two functions and nothing else.
#include "basalt/adapter/cuts.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace basalt::adapter;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    failures += ok ? 0 : 1;
}

bool valid(const std::vector<CardRange>& cuts, int64_t n_layers) {
    std::string err;
    return validate_cuts(cuts, n_layers, err);
}

int owners(const Place& place, const std::vector<CardRange>& cuts) {
    int n = 0;
    for (size_t c = 0; c < cuts.size(); ++c)
        if (place_on_card(place, (int) c, (int) cuts.size(), cuts[c].first, cuts[c].last)) ++n;
    return n;
}

Place layer_place(int layer, int experts = 0) {
    Place p;
    p.layer = layer;
    p.experts = experts;
    return p;
}

Place embedding_place() {
    Place p;
    p.kind = Place::Kind::Embedding;
    return p;
}

Place head_place() {  // a non-layer place that is not the embedding: the head
    Place p;
    p.kind = Place::Kind::Product;
    return p;
}

}  // namespace

int main() {
    // -- the cuts tile the layers
    check(valid({{0, 0, 6}}, 6), "one card takes every layer");
    check(valid({{0, 0, 3}, {1, 3, 6}}, 6), "two cards tile the layers");
    check(valid({{0, 0, 0}, {1, 0, 6}}, 6), "an empty first cut still tiles");
    check(valid({{0, 0, 6}, {1, 6, 6}}, 6), "an empty last cut still tiles");
    check(!valid({}, 6), "no cards hold no layer");
    check(!valid({{0, 1, 6}}, 6), "a cut starting past layer 0 leaves a gap");
    check(!valid({{0, 0, 3}, {1, 4, 6}}, 6), "a gap between cuts is refused");
    check(!valid({{0, 0, 4}, {1, 3, 6}}, 6), "overlapping cuts are refused");
    check(!valid({{0, 0, 5}}, 6), "a cut ending early is refused");
    check(!valid({{0, 0, 7}}, 6), "a cut past the last layer is refused");
    check(!valid({{0, 3, 2}}, 6), "a backwards cut is refused");
    check(!valid({{0, 0, 6}}, -1), "a negative layer count is refused");

    // -- every place on exactly one card, on a two-card cut
    const std::vector<CardRange> two = {{0, 0, 3}, {1, 3, 6}};
    bool exactly_once = true;
    for (int l = 0; l < 6; ++l) exactly_once &= owners(layer_place(l), two) == 1;
    exactly_once &= owners(layer_place(2, 4), two) == 1;  // a routed expert's place
    check(exactly_once, "every layer's places, experts' too, on exactly one card");
    check(place_on_card(layer_place(0), 0, 2, 0, 3) && !place_on_card(layer_place(0), 1, 2, 3, 6),
          "layer 0 on card 0 only");
    check(place_on_card(layer_place(5), 1, 2, 3, 6) && !place_on_card(layer_place(5), 0, 2, 0, 3),
          "layer 5 on card 1 only");
    check(owners(embedding_place(), two) == 1 && place_on_card(embedding_place(), 0, 2, 0, 3),
          "the embedding on card 0 only");
    check(owners(head_place(), two) == 1 && place_on_card(head_place(), 1, 2, 3, 6),
          "a head on the last card only");
    check(!place_on_card(layer_place(0), 2, 2, 0, 3) && !place_on_card(embedding_place(), -1, 2, 0, 3),
          "a card outside the cut takes nothing");

    // -- one card: everything, including both boundary places
    const std::vector<CardRange> one = {{0, 0, 6}};
    check(owners(layer_place(3), one) == 1 && owners(embedding_place(), one) == 1 && owners(head_place(), one) == 1,
          "one card takes every place");

    // -- empty cuts take no layer, but a boundary card still takes its non-layer place
    const std::vector<CardRange> empty_first = {{0, 0, 0}, {1, 0, 6}};
    check(owners(layer_place(0), empty_first) == 1 && place_on_card(layer_place(0), 1, 2, 0, 6),
          "an empty first cut takes no layer");
    check(place_on_card(embedding_place(), 0, 2, 0, 0), "an empty first cut still takes the embedding");
    const std::vector<CardRange> empty_last = {{0, 0, 6}, {1, 6, 6}};
    check(owners(layer_place(5), empty_last) == 1 && place_on_card(layer_place(5), 0, 2, 0, 6),
          "an empty last cut takes no layer");
    check(place_on_card(head_place(), 1, 2, 6, 6), "an empty last cut still takes the head");

    // -- three cards: interior cards take layers only
    const std::vector<CardRange> three = {{0, 0, 2}, {1, 2, 4}, {2, 4, 6}};
    check(owners(layer_place(3), three) == 1 && place_on_card(layer_place(3), 1, 3, 2, 4),
          "an interior card takes its layers");
    check(!place_on_card(embedding_place(), 1, 3, 2, 4) && !place_on_card(head_place(), 1, 3, 2, 4),
          "an interior card takes no non-layer place");

    // -- fuzz: random cuts (empty and asymmetric included) and place shapes (expert counts, dims) -> every place on
    // exactly one card, the layer ranges disjoint and covering [0, n_layers), the embedding on card 0 and a head on
    // the last. Placement is by layer and kind only, so no rank/expert shape may move a place.
    {
        std::mt19937_64 rng(20261227);
        bool tiling = true, exactly_once = true, boundaries = true, disjoint = true;
        for (int iter = 0; iter < 2000; ++iter) {
            const int64_t n_layers = (int64_t) (rng() % 41);              // 0..40 layers
            const int cards = 1 + (int) (rng() % 4);                      // 1..4 cards
            std::vector<int64_t> bounds;
            for (int c = 1; c < cards; ++c) bounds.push_back((int64_t) (rng() % (uint64_t) (n_layers + 1)));
            std::sort(bounds.begin(), bounds.end());                      // duplicates: empty cuts
            std::vector<CardRange> cuts;
            int64_t first = 0;
            for (int c = 0; c < cards; ++c) {
                const int64_t last = c + 1 < cards ? bounds[(size_t) c] : n_layers;
                cuts.push_back({c, first, last});
                first = last;
            }
            if (!valid(cuts, n_layers)) tiling = false;
            int64_t covered = 0;
            for (const CardRange& cut : cuts) covered += cut.last - cut.first;
            if (covered != n_layers) disjoint = false;                    // ranges tile, so no overlap or gap
            for (int64_t l = 0; l < n_layers; ++l) {
                for (int experts : {0, 1, 4, 16}) {
                    Place p = layer_place((int) l, experts);
                    p.in = 1 + (int) (rng() % 4096);                      // dims/rank shapes must not move a place
                    p.out = 1 + (int) (rng() % 4096);
                    if (owners(p, cuts) != 1) exactly_once = false;
                    int owner = -1;
                    for (size_t c = 0; c < cuts.size(); ++c)
                        if (place_on_card(p, (int) c, (int) cuts.size(), cuts[c].first, cuts[c].last)) owner = (int) c;
                    if (owner < 0 || l < cuts[(size_t) owner].first || l >= cuts[(size_t) owner].last) exactly_once = false;
                }
            }
            if (owners(embedding_place(), cuts) != 1 || !place_on_card(embedding_place(), 0, cards, cuts[0].first, cuts[0].last))
                boundaries = false;
            if (owners(head_place(), cuts) != 1 ||
                !place_on_card(head_place(), cards - 1, cards, cuts.back().first, cuts.back().last))
                boundaries = false;
        }
        check(tiling, "fuzz: 2000 random cuts (empty and asymmetric) all tile their layer count");
        check(disjoint, "fuzz: cut ranges are disjoint and cover every layer");
        check(exactly_once, "fuzz: every layer place, any expert count or dims, on exactly one card");
        check(boundaries, "fuzz: the embedding on card 0 and a head on the last card, always");
    }

    if (failures != 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
