// include/basalt/core/kv_floor.hpp - the --kv-pool value: elastic (on), a floor of N tokens held from start, or the whole
// pool held (full). One parse and one wording for the engine's flag and the server's config entry.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "basalt/core/start_refusal.hpp"

namespace basalt::core {

constexpr int64_t kKvFloorFull = -1;   ///< the floor is everything the pool could need: --max-running x --max-context

/// A --kv-pool value: "on" -> 0 (elastic, no floor), "full" -> kKvFloorFull, a token count (a plain integer or one with a
/// k or M suffix, x1000 and x1000000) -> that count. False with `err` for anything else.
bool parse_kv_floor(const std::string& v, int64_t& floor, std::string& err);

/// The bytes of KV a floor holds: `bytes(p)` is what one conversation of p positions maps (its fixed regions included). full:
/// every one of `slots` conversations at the whole `context`; N tokens: whole conversations of `context` and the rest in one,
/// never more than full. (A floor larger than the conversations it spreads over is not larger than full.)
template <class F>
uint64_t kv_floor_size(int64_t floor, int slots, int64_t context, F bytes) {
    if (floor == 0 || slots < 1 || context < 1) return 0;
    if (floor == kKvFloorFull || floor >= (int64_t) slots * context) return (uint64_t) slots * bytes(context);
    const int64_t whole = floor / context, rest = floor % context;
    return (uint64_t) whole * bytes(context) + (rest > 0 ? bytes(rest) : 0);
}

/// The floor in words: "on", "full" or "300000 tokens".
std::string kv_floor_text(int64_t floor);

/// What a floor holds on one card: `slots` conversations of at most `context` positions, `conv(p)` the pages one of p
/// positions maps there (its fixed regions included). `first`, when set, is the same for the first slot's conversation, where
/// that slot maps differently (a session whose state is not a range of the pool): the floor's first conversation is its.
struct KvFloorPlan {
    int slots = 1;
    int64_t context = 0;
    std::function<uint64_t(int64_t)> conv;
    std::function<uint64_t(int64_t)> first = nullptr;
    uint64_t bytes(int64_t floor) const;
    /// The largest floor in tokens (at most every slot at the whole context) whose bytes fit in `room`: the count a refusal
    /// names.
    int64_t fit(uint64_t room) const;
};

/// The device bytes a pooled range maps to hold `bytes` (its first bytes, of a range reserved past them): whole allocation
/// granules of `gran` (ElasticArray::span with one granule a step); `bytes` itself for `gran` 0.
inline uint64_t kv_pages(uint64_t bytes, uint64_t gran) { return gran && bytes ? (bytes + gran - 1) / gran * gran : bytes; }

/// A model's KV floor on one card, from its pack's geometry and the flags alone (nothing allocated, no session read): the
/// one answer its start holds (hold_kv_floor) and its dry run lays out (model::plan_kv_floor). A model family computes it
/// in one function that both call; a model without a KV pool has none.
struct KvFloorShape {
    std::string label;    ///< "CUDA1" on one card of several, else ""
    /// --max-running's slots (the slots asked, whatever the start makes), --max-context, and `conv(p)`: the pages a
    /// conversation of p positions maps on the card, every cache it backs from the pool (a drafter's included), allocation
    /// granules counted (kv_pages)
    KvFloorPlan plan;
    /// What the start still places on the card once the floor is held: the expert tier's least placement
    /// (ExpertTier::least_free) and what is staged before it. 0 for a start that holds its floor last.
    uint64_t after = 0;
};

/// The room a floor may take on a card: the pool's `budget`, and the card's `free` memory less `after`, what the start
/// still places on the card once the floor is held (the expert tier's least placement and what is staged before it),
/// whichever is less.
uint64_t kv_floor_room(uint64_t budget, uint64_t free, uint64_t after);

/// The floor as a refusal names it: "full (16x1048576)" (slots x context) or the count of tokens.
std::string kv_floor_asked(int64_t floor, int slots, int64_t context);

/// `card: ` before a refusal on one card of several; "" on one card (the server's line names the model).
inline std::string card_prefix(const std::string& card) { return card.empty() ? card : card + ": "; }

/// One card's floor beside the room the start leaves it: `label` names the card when there are several ("CUDA1"), else "".
struct KvFloorCard {
    std::string label;
    KvFloorPlan plan;
    uint64_t room = 0;
};

/// "" when `floor` fits every card's room; else the refusal: the first card it does not fit, with the numbers, and the
/// largest count of tokens that fits every card (the count a run with it starts with).
std::string kv_floor_refusal(int64_t floor, const std::vector<KvFloorCard>& cards);

/// A KV pool's start on one card: its `budget` must hold one conversation of the whole context (`plan.bytes(plan.context)`,
/// what the first takes from the pool). "" when it does; else the refusal, which no floor would change (a floor is
/// refused on its own: hold_kv_floor, model::plan_kv_floor).
std::string kv_pool_context_refusal(const std::string& label, const KvFloorPlan& plan, uint64_t budget);

}  // namespace basalt::core
