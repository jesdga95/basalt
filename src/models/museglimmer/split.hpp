// src/models/museglimmer/split.hpp - gpu-mode split for Muse Glimmer (docs/architecture/multi-gpu.md): the layers cut
// between up to 8 cards in order, each layer's weights and cells on its card. The main card keeps the embedding, the head
// and sampling, the image encoder's region and the conversation's fixed region; a window or prompt chunk crosses from card
// to card as fp32 rows, so the cut rounds nothing.
#pragma once

#include "basalt/model/memory_plan.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/pack.hpp"

#include <algorithm>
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

/// Both cards can keep a global INT8 read across staging planes in the unused packed down input.
/// Without that space, a later card can still expand a cache that fits in one pair of planes.
enum class SplitStage { None, Whole, Slabs };

inline SplitStage split_stage(const Pack& pack, const CardCut& cut, int l0, KvType kv) {
    if (cut.cards() != 2 || pack.has_stq || kv != KvType::I8) return SplitStage::None;
    if (!pack.mx8 && cut.device_of(0) != cut.device_of(1)) return SplitStage::Slabs;
    return l0 == 0 ? SplitStage::None : SplitStage::Whole;
}

/// A tree window's compact, one TreeCompact per card in card order: each card's part holds only its own layers'
/// caches (a card's cells live on that card, so a part must run on that card's stream). `base` carries the kept
/// path, its length and w0; `caches` and `cell_bytes` are indexed by layer. A card with no layers gets an empty part.
inline std::vector<TreeCompact> tree_compacts_by_card(const CardCut& cut, const SegKv* caches, const int32_t* cell_bytes,
                                                      const TreeCompact& base) {
    std::vector<TreeCompact> parts;
    parts.reserve((size_t) cut.cards());
    for (int card = 0; card < cut.cards(); ++card) {
        TreeCompact sub;
        sub.len = base.len;
        sub.w0 = base.w0;
        std::copy(base.path, base.path + base.len, sub.path);
        int idx = 0;
        for (int l = cut.begin(card); l < cut.end(card); ++l) {
            sub.c[idx] = caches[(size_t) l];
            sub.cell_bytes[idx] = cell_bytes[(size_t) l];
            ++idx;
        }
        sub.n = idx;
        parts.push_back(std::move(sub));
    }
    return parts;
}

/// What a split divides (model::SplitSpec) for `cards`: per layer its device-allocated pack bytes (every blk.N tensor,
/// BF16 norms widened to fp32) plus its 16-byte-aligned cells at `context` (a global layer) or a window and a chunk (a
/// window layer) for one conversation; per card what it holds whatever its layers: the main card `main_fixed`
/// (embedding, head, the fixed region, the shared scratch and anything the caller adds, such as the image encoder's
/// room), every card `card_fixed` (its scratch, prompt buffers and VMM granule slack); per card its free bytes past
/// `reserve` on the main card and `kSplitMargin` on each later card.
model::SplitSpec split_spec_of(const Pack& pack, int64_t context, KvType kv, const model::GpuCards& cards, uint64_t main_fixed,
                               uint64_t card_fixed, uint64_t reserve, bool kv_host_vmm = false);

/// What every later card keeps free past its part.
constexpr uint64_t kSplitMargin = 512ull << 20;

/// The card where a post-load split floor check came up short.
struct SplitFitMiss {
    int card = -1;
    uint64_t need = 0;
    uint64_t free = 0;
    uint64_t shortfall() const { return need > free ? need - free : 0; }
};

/// Whether the split cut was picked automatically and may retry a nearby cut on a post-load floor miss.
inline bool split_auto_cut(const model::GpuCards& gpus) {
    return gpus.mode == program::GpuMode::Split && gpus.cards.size() > 1 && gpus.given.empty() && gpus.diag_cut <= 0 &&
           !gpus.diag_same;
}

/// Lowers `cards.cards[card].free` so the next cut frees at least `shortfall` bytes relative to `cut.need[card]`.
/// Returns false when no tightening is possible.
inline bool tighten_split_cards(model::GpuCards& cards, const model::SplitCut& cut, uint64_t reserve, int card, uint64_t shortfall) {
    if (card < 0 || (size_t) card >= cards.cards.size() || (size_t) card >= cut.need.size() || shortfall == 0) return false;
    const uint64_t keep = card == 0 ? reserve : kSplitMargin;
    const uint64_t old_free = cards.cards[(size_t) card].free;
    const uint64_t old_room = old_free > keep ? old_free - keep : 0;
    const uint64_t planned = std::min(cut.need[(size_t) card], old_room);
    const uint64_t new_room = planned > shortfall ? planned - shortfall : 0;
    const uint64_t new_free = keep + new_room;
    if (new_free >= old_free) return false;
    cards.cards[(size_t) card].free = new_free;
    return true;
}

/// Main card's resolved VRAM reserve in bytes for a split start.
uint64_t split_main_reserve(const model::LoadRequest& req);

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
