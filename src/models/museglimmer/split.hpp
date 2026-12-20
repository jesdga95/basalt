// src/models/museglimmer/split.hpp - gpu-mode split for Muse Glimmer (docs/architecture/multi-gpu.md): the layers cut
// between up to 8 cards in order, each layer's weights and cells on its card. The main card keeps the embedding, the head
// and sampling, the image encoder's region and the conversation's fixed region; a window or prompt chunk crosses from card
// to card as fp32 rows, so the cut rounds nothing.
#pragma once

#include "basalt/model/memory_plan.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/pack.hpp"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

/// The most cards a split takes.
constexpr int kSplitCards = 8;

/// Where the layers run: card i runs layers [first[i], first[i + 1]) (the last up to n) on devices[i]. One card: first
/// {0}, devices {the main card}.
struct CardCut {
    std::vector<int> first{0};
    std::vector<int> devices{0};
    int n_layers = 0;
    int cards() const { return (int) first.size(); }
    bool split() const { return cards() > 1; }
    int begin(int card) const { return first[(size_t) card]; }
    int end(int card) const { return card + 1 < cards() ? first[(size_t) card + 1] : n_layers; }
    int card_of(int l) const;
    int device_of(int card) const { return devices[(size_t) card]; }
};

/// What a split divides (model::SplitSpec) for `cards`: per layer its pack bytes (every blk.N tensor) plus its cells at
/// `context` (a global layer) or a window and a chunk (a window layer) for one conversation; per card what it holds
/// whatever its layers: the main card `main_fixed` (embedding, head, the fixed region, the shared scratch and anything
/// the caller adds, such as the image encoder's room), every card `card_fixed` (its scratch and prompt buffers); per card
/// its free bytes past `reserve` on the main card and `kSplitMargin` on each later card.
model::SplitSpec split_spec_of(const Pack& pack, int64_t context, KvType kv, const model::GpuCards& cards, uint64_t main_fixed,
                               uint64_t card_fixed, uint64_t reserve);

/// What every later card keeps free past its part.
constexpr uint64_t kSplitMargin = 512ull << 20;

/// Caps a card's KV pool budget to what the active slots can use at most.
inline uint64_t cap_kv_pool_budget(uint64_t room, uint64_t max_need) { return room < max_need ? room : max_need; }

/// Caps the logged KV position capacity to `max(sessions, 1) * ctx` without overflow.
inline int64_t cap_kv_pool_positions(int64_t raw_positions, int64_t sessions, int64_t ctx) {
    if (raw_positions <= 0 || ctx <= 0) return 0;
    const int64_t slots = sessions > 0 ? sessions : 1;
    const int64_t cap = slots > std::numeric_limits<int64_t>::max() / ctx ? std::numeric_limits<int64_t>::max() : slots * ctx;
    return raw_positions < cap ? raw_positions : cap;
}

/// The dry run of a split start (memory_plan.hpp): the cut over the asked cards and each card's part.
void plan_split_memory(const model::MemoryAsk& ask, const Pack& pack, int64_t want, KvType kv, model::MemoryPlan& p);

}  // namespace basalt::models::museglimmer
