// src/models/qwen35/tier_room.hpp - what the expert tier's homes take of the card, and what the rest of the model leaves it.
#pragma once

#include "models/qwen35/sizing.hpp"

namespace basalt::models::qwen35 {

/// What the tier's homes take of the card, and what the rest of the model leaves beside them.
///
/// Both the dry run and the loader ask this, so they size the tier the same way: the dry run's verdict and the loader's
/// placement must agree, or the plan refuses a model the loader would have loaded.
///
/// `free_b` is the card's free VRAM *after* the dense weights are placed, `need` the bytes the rest of the model takes
/// beside the tier's homes (the sessions, the scratch, the reserve and the pool's spare), `slot` one expert's aligned
/// bytes, `layers` the tier's layers (the model's, plus the drafter's) and `n_expert` the experts a layer has.
///
/// The homes hold one slot of every layer, and a prompt stages the rest of a layer in two buffers, so
/// `h * layers + 2 * (n_expert - h)` slots must fit what `need` leaves of `free_b`. `expert_cache` and `diag_tier_vram`
/// cap it when they are given.
struct TierRoom {
    int64_t homes = 0;    ///< the experts of each layer the card holds
    int64_t stage = 0;    ///< the experts of each layer a prompt stages beside them
    uint64_t slot = 0;    ///< one expert's aligned bytes
};

/// The tier's homes and their staging, from the card's room and what the rest of the model takes beside them.
TierRoom tier_room(uint64_t free_b, uint64_t need, uint64_t slot, int layers, int n_expert, int expert_cache,
                    int diag_tier_vram);

/// The bytes the rest of the model takes beside the tier's homes: the sessions, the tier's scratch, the reserve and the
/// pool's spare. The loader passes this to the tier; the dry run charges it the same way.
uint64_t tier_need(const dense::Geometry& g, const dense::Options& o, const model::LoadRequest& req, bool mtp,
                    int split_at = 0);

}  // namespace basalt::models::qwen35
