// src/models/qwen35/tier_room.cpp - what the expert tier's homes take of the card, and what the rest of the model leaves it.
#include "models/qwen35/tier_room.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <algorithm>

namespace basalt::models::qwen35 {

TierRoom tier_room(uint64_t free_b, uint64_t need, uint64_t slot, int layers, int n_expert, int expert_cache,
                    int diag_tier_vram) {
    // The homes hold one slot of every layer, and a prompt stages the rest of a layer in two buffers, so
    // `h * layers + 2 * (n_expert - h)` slots must fit what `need` leaves of the card.
    const uint64_t left = free_b > need ? free_b - need : 0;
    const uint64_t all = 2 * (uint64_t) n_expert * slot;   // the staging a prompt takes of the most off the card
    const uint64_t one_each = (uint64_t) layers * slot;
    int64_t h = 0;
    if (left > all && one_each > 2 * slot) h = (int64_t) ((left - all) / (one_each - 2 * slot));
    h = std::min<int64_t>(h, n_expert);
    if (expert_cache > 0) h = std::min<int64_t>(h, expert_cache / layers);
    if (diag_tier_vram >= 0) h = std::min<int64_t>(h, diag_tier_vram);
    TierRoom out;
    out.homes = std::max<int64_t>(h, 0);
    out.stage = (int64_t) n_expert - out.homes;
    out.slot = slot;
    return out;
}

uint64_t decode_copies_bytes(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o, bool mtp) {
    uint64_t copies = 0;
    // the decode windows' Q8_0 planes copies of the layers' projections (decode_planes)
    for (const TensorInfo& t : gg.tensors()) {
        const bool stack = t.name.starts_with("blk.") || (mtp && t.name.starts_with("mtp."));
        if (stack && t.shape.size() == 2 && on_card(t.name, o, 0, g.n_layers) && !t.name.ends_with("ffn_gate_inp.weight") &&
            !t.name.ends_with("ffn_gate_inp_shexp.weight"))
            copies += core::cuda_malloc_bytes(dense::q8_planes_bytes((int) t.type, (int64_t) t.shape[1], (int64_t) t.shape[0]));
    }
    // and the drafter's head as NVFP4 planes of its listed tokens (an F8 head)
    const TensorInfo* head = gg.find("output.weight");
    if (mtp && head && (int) head->type == 44) {
        const int64_t nv = dense::mtp_head_rows(44, (int64_t) head->shape[1], g.n_vocab);
        if (nv < g.n_vocab && kernels::nvfp4p::fits(nv, (int64_t) head->shape[0]))
            copies += core::cuda_malloc_bytes(kernels::nvfp4p::bytes(nv, (int64_t) head->shape[0])) + core::cuda_malloc_bytes(16);
    }
    return copies;
}

uint64_t tier_need(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o, const model::LoadRequest& req,
                   bool mtp, int split_at) {
    // The sessions and the model's own scratch (what the tier's room counts beside the rest of the model, so the card
    // keeps h of each layer's experts in what is left), the decode windows' copies, the reserve and the pool's spare.
    const uint64_t full_s = dense::session_bytes(g, o.max_context, mtp, o.kv_format(), o.kv_resident, 0, split_at);
    const uint64_t need_b = dense::shared_bytes(g, o.max_context, o.sessions, o.kv_format(), o.kv_resident) +
                            (o.kv_pool ? full_s : (uint64_t) o.sessions * full_s);
    return need_b + dense::tier_scratch_bytes(g) + decode_copies_bytes(gg, g, o, mtp) +
           ((uint64_t) vram_reserve(req).mib << 20) + dense::pool_spare_bytes(o);
}

}  // namespace basalt::models::qwen35
