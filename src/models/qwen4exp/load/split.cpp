// src/models/qwen4exp/load/split.cpp - see split.hpp.
#include "split.hpp"

#include "basalt/core/weights.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"

#include <cstdlib>

namespace basalt::models::qwen4exp::engine_local {

// What a card holds before its experts, by block: its layers' dense weights (the arena, the native and int8 projections,
// the 8-bit hyper-connection copies) and session; and what every card holds whatever its layers. Each card's expert cache fills what
// is left, so the cut divides these bytes.
basalt::model::SplitSpec LayerSplit::split_spec(const basalt::model::GpuCards& c) const {
    constexpr uint64_t kMainOtherBytes = 100ull << 20;   // what CUDA0 holds beside its dense weights before the experts: buffers and tables
    const basalt::core::ModelGeometry& g = *in_.g;
    basalt::model::SplitSpec spec;
    std::vector<uint64_t> pool_l, nat_l;
    uint64_t pool_sh = 0, nat_sh = 0;
    std::string err;
    if (!basalt::core::WeightTable::pool_bytes_by_layer(*in_.pack, g.n_layers, pool_l, pool_sh, err, in_.skip) ||
        !basalt::core::NativeDense::plan_bytes_by_layer(*in_.native_shards, true, g.n_layers, nat_l, nat_sh, err))
        return spec;   // (no layers: split_cut refuses)
    auto block_of = [](const std::string& n) -> long {
        return n.rfind("blk.", 0) == 0 ? std::strtol(n.c_str() + 4, nullptr, 10) : -1;
    };
    std::vector<uint64_t> i8_l;
    uint64_t i8_sh = 0;   // (the int8 projections outside a layer go with CUDA0)
    in_.dense_i8->bytes_by_layer(g.n_layers, i8_l, i8_sh);
    const uint64_t hc8_sh = basalt::core::Verifier::hc8_plan_bytes([&](const std::string& n) { return block_of(n) < 0; }, g);
    const uint64_t sess0 = basalt::core::session_bytes(g, in_.max_context, in_.k, 0, 0);   // a session's part outside any layer
    uint64_t base_layers = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const uint64_t lb = pool_l[(size_t) l] + nat_l[(size_t) l] + i8_l[(size_t) l] +
                            basalt::core::Verifier::hc8_plan_bytes([&](const std::string& n) { return block_of(n) == l; }, g) +
                            basalt::core::session_bytes(g, in_.max_context, in_.k, l, l + 1) - sess0;
        spec.layer.push_back(lb);
        base_layers += lb;
    }
    uint64_t total_room = 0;
    for (size_t i = 0; i < c.cards.size(); ++i) {
        spec.fixed.push_back(pool_sh + nat_sh + hc8_sh + sess0 + (i == 0 ? kMainOtherBytes + i8_sh : 0));
        const uint64_t r = in_.room ? in_.room(i) : 0;
        spec.room.push_back(r);
        total_room += r;
    }
    // With DFlash 2 on the last stage beside the output head, balance total VRAM (dense + KV + per-layer experts +
    // each card's already-occupied/reserved VRAM) whenever the whole expert set fits across the cards with margin, so
    // neither card spills experts while the other sits with gigabytes of unused VRAM.
    if (in_.balance_experts && !g.dense() && !spec.fixed.empty()) {
        const uint64_t slot0 = in_.extra_slots > 0 ? basalt::core::slot_state_bytes(g, in_.max_context, 0, 0) : 0;
        uint64_t exp_total = 0, extra_kv_total = 0;
        std::vector<uint64_t> extra_l((size_t) g.n_layers, 0);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const uint64_t eb = (uint64_t) g.n_expert * ((basalt::kernels::cpu::expert_layout().blob_bytes(l) + 255) / 256 * 256);
            const uint64_t sb = in_.extra_slots > 0
                                    ? (uint64_t) in_.extra_slots * (basalt::core::slot_state_bytes(g, in_.max_context, l, l + 1) - slot0)
                                    : 0;
            extra_l[(size_t) l] = eb + sb;
            exp_total += eb;
            extra_kv_total += sb;
        }
        uint64_t fixed_total = 0;
        for (uint64_t f : spec.fixed) fixed_total += f + (uint64_t) in_.extra_slots * slot0;
        if (base_layers + exp_total + extra_kv_total + fixed_total + (1ull << 29) <= total_room) {
            for (int64_t l = 0; l < g.n_layers; ++l) spec.layer[(size_t) l] += extra_l[(size_t) l];
            for (size_t i = 0; i < spec.fixed.size(); ++i)
                spec.fixed[i] += (uint64_t) in_.extra_slots * slot0;
            // Check whether an unshifted symmetric cut already fits every card's room (which keeps Stage 0 <= Stage 1
            // for 2-GPU pipelining and minimizes remote DFlash 2 taps). Only shift by each card's pre-existing/reserved
            // VRAM (vision, head, DFlash 2) when the symmetric cut would overflow a card.
            bool sym_fits = false;
            if (spec.fixed.size() == 2) {
                uint64_t half_need = 0, total_l = 0;
                for (uint64_t lb : spec.layer) total_l += lb;
                const uint64_t target = (total_l + spec.fixed[0] + spec.fixed[1]) / 2;
                int best = 1;
                uint64_t best_off = ~0ull;
                uint64_t acc = spec.fixed[0];
                for (int l = 0; l + 1 < g.n_layers; ++l) {
                    acc += spec.layer[(size_t) l];
                    const uint64_t off = acc > target ? acc - target : target - acc;
                    if (off < best_off) { best_off = off; best = l + 1; }
                }
                for (int l = 0; l < best; ++l) half_need += spec.layer[(size_t) l];
                const uint64_t need0 = spec.fixed[0] + half_need;
                const uint64_t need1 = spec.fixed[1] + (total_l - half_need);
                sym_fits = need0 <= spec.room[0] && need1 <= spec.room[1];
            }
            if (!sym_fits && in_.total_vram) {
                for (size_t i = 0; i < spec.fixed.size(); ++i) {
                    const uint64_t tv = in_.total_vram(i);
                    if (tv > spec.room[i]) {
                        const uint64_t used = tv - spec.room[i];
                        spec.fixed[i] += used;
                        spec.room[i] += used;
                    }
                }
            }
        }
    }
    return spec;
}

bool LayerSplit::split_place(const basalt::model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    (void) err;
    in_.split_at->assign(cut.first.begin() + 1, cut.first.end());
    in_.split_devs->assign(devices.begin() + 1, devices.end());
    return true;
}

}  // namespace basalt::models::qwen4exp::engine_local
