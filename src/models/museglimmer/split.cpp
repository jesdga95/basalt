// src/models/museglimmer/split.cpp - see split.hpp.
#include "models/museglimmer/split.hpp"

#include "models/museglimmer/model.hpp"

#include <cstdlib>
#include <string>

namespace basalt::models::museglimmer {


int CardCut::card_of(int l) const {
    int c = 0;
    while (c + 1 < cards() && l >= first[(size_t) c + 1]) ++c;
    return c;
}

model::SplitSpec split_spec_of(const Pack& pack, int64_t context, KvType kv, const model::GpuCards& cards, uint64_t main_fixed,
                               uint64_t card_fixed, uint64_t reserve) {
    const Geometry& g = pack.geo;
    model::SplitSpec s;
    s.layer.assign((size_t) g.n_layers, 0);
    for (const auto& [name, t] : pack.tensors) {
        if (name.rfind("blk.", 0) != 0) continue;
        const int l = std::atoi(name.c_str() + 4);
        if (l >= 0 && l < g.n_layers) s.layer[(size_t) l] += t.bytes;
    }
    const uint64_t cell = (uint64_t) kv_cell_bytes(kv, g.n_kv, g.hd);
    for (int l = 0; l < g.n_layers; ++l)
        s.layer[(size_t) l] += 2 * cell * (g.swa[(size_t) l] ? (uint64_t) g.window + kChunk : (uint64_t) context);
    for (size_t i = 0; i < cards.cards.size(); ++i) {
        s.fixed.push_back(card_fixed + (i == 0 ? main_fixed : 0));
        const uint64_t keep = kSplitMargin + (i == 0 ? reserve : 0);
        const uint64_t free = cards.cards[i].free;
        s.room.push_back(free > keep ? free - keep : 0);
    }
    return s;
}

}  // namespace basalt::models::museglimmer
