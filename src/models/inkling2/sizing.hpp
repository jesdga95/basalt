// src/models/inkling2/sizing.hpp - the bytes an Inkling 2 start places, from the pack alone: what the layer split divides
// and the dry run of a start (memory_plan.hpp).
#pragma once

#include "basalt/model/memory_plan.hpp"
#include "models/inkling2/pack.hpp"

#include <cstdint>

namespace basalt::models::inkling2 {

/// What the second card of gpu-mode peer keeps beyond the experts: the prompt path's buffers (a lane like the main card's),
/// its kernels' modules and the driver's own rounding.
constexpr uint64_t kPeerSpare = 1ull << 30;

/// Free VRAM below which the driver pages GPU memory.
uint64_t driver_floor();
/// Whether the pack carries the fused projections in BF16 (converted with --trunk bf16): the first layer's q rows say so.
bool trunk_bf16(const Pack& pack);
/// A layer's dense bytes on its card: the fused projection, the output rows, their scale planes and, for a BF16 trunk, its
/// copy beside the Q8_0 one.
uint64_t layer_dense_bytes(const Pack& pack, bool bf16_trunk);
/// The drafter's weights on the main card (--spec 2 and up): its tensors as the pack stores them, those it maps from host
/// memory aside (the card's conversions to NVFP4 and Q8_0 hold a little less).
uint64_t drafter_bytes(const Pack& pack);
/// The bytes the layer split divides (model/multi_gpu.hpp), rooms aside: per layer its experts, dense rows and every slot's
/// caches of its visits at the context; per card what it holds whatever its layers. `gran`: the KV pool's granule.
model::SplitSpec split_bytes(const Pack& pack, const model::LoadRequest& req, uint64_t gran);
/// The dry run of a start (memory_plan.hpp).
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

}  // namespace basalt::models::inkling2
