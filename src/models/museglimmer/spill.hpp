// src/models/museglimmer/spill.hpp - single-card pinned host-RAM offload for Muse Glimmer: zero-copy mapped token_embd
// and interleaved double-buffered PCIe layer streaming. When all weights and context fit on the card (24/32 GB GPUs),
// the plan leaves everything on the card and allocates no host buffers or staging slots.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

/// Byte offsets of a layer's five NVFP4 projection matrices packed into one 4 KiB-aligned slab (used for both
/// resident slabs, avoiding per-matrix 2 MiB allocator rounding, and the 2-slot PCIe staging ring).
struct SpillLayout {
    uint64_t off_qgkv = 0, off_o = 0, off_gate = 0, off_up = 0, off_down = 0;
    uint64_t stage_bytes = 0;
    uint64_t layer_vram_saved = 0;
    uint64_t stage_vram_cost = 0;
};

struct SpillPlan {
    bool embd_host = false;
    int n_spill = 0;
    uint64_t slot_bytes = 0;        ///< largest staged layer, shared by the two GPU slots
    std::vector<int> layer_order;   ///< layer l -> spill index 0 .. n_spill - 1, or -1 if resident on the card
    uint64_t embd_vram_saved = 0;
    uint64_t host_bytes = 0;
    uint64_t vram_saved = 0;
};

SpillLayout make_spill_layout(const Geometry& g);
uint64_t full_card_weight_bytes(const Pack& pack, const model::LoadRequest& req, int64_t want);
std::vector<int> interleaved_spill_order(int n_layers, int n_spill);

/// Shared planner for plan() and plan_memory(). Returns false with `err` set when host RAM or card VRAM cannot hold
/// even a fully spilled layout.
bool compute_spill_plan(const Pack& pack, const model::LoadRequest& req, uint64_t card_free, uint64_t host_avail,
                        int64_t want, KvType kv, SpillPlan& sp, SpillLayout& lay, std::string& err);

}  // namespace basalt::models::museglimmer
