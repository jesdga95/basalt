// src/models/qwen4exp/load/split.cpp - see split.hpp.
#include "split.hpp"

#include "basalt/core/weights.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"

#include <algorithm>
#include <cstdlib>
#include <set>

namespace basalt::models::qwen4exp::engine_local {

model::SplitKv add_split_sessions(model::SplitSpec& spec, const model::GpuCards& cards, const core::ModelGeometry& g,
                                  int64_t k, int64_t want, int64_t floor) {
    // The full context selects the resident window. Only the index and RoPE start at the floor.
    const bool streamed = floor > 0 && core::qsa_state_host_bytes(g, want) > 0;
    const int64_t cells = streamed || !floor ? want : floor;
    const uint64_t empty = core::session_bytes(g, cells, k, 0, 0, streamed);
    uint64_t fixed = empty, qsa = 0;
    if (streamed) {
        const uint64_t gran = core::KvArena::map_granularity();
        // Even an empty range includes one QSA state. Move it into the per-layer charge, leaving RoPE shared.
        qsa = core::qsa_state_bytes(g, want, false, 0, true) + core::qsa_kv_floor_bytes(g, want, 1, false, gran, floor);
        fixed += core::session_kv_floor_bytes(g, want, 0, 0, true, gran, floor);
        fixed -= qsa;
    }
    model::SplitKv kv;
    kv.fixed.assign(spec.fixed.size(), fixed);
    for (uint64_t& f : spec.fixed) f += fixed;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const uint64_t bytes = streamed && core::is_qsa_layer(g, l) ? qsa :
            core::session_bytes(g, cells, k, l, l + 1, streamed) - empty;
        kv.layer.push_back(bytes);
        spec.layer[(size_t) l] += bytes;
    }
    // A very short stage with no attention layer still needs the session's one QSA state.
    // Recompute surcharges from the base fixed costs after any cut shift so a stage that gains an
    // attention layer drops its surcharge; break any rare boundary cycle conservatively with the union.
    const int64_t interval = std::max<int64_t>(g.qsa_interval, 1);
    const std::vector<uint64_t> base_spec_fixed = spec.fixed;
    const std::vector<uint64_t> base_kv_fixed = kv.fixed;
    std::vector<uint8_t> has_surcharge(spec.fixed.size(), 0);
    std::set<std::vector<uint8_t>> seen;
    auto apply_surcharge = [&](const std::vector<uint8_t>& mask) {
        for (size_t i = 0; i < mask.size(); ++i) {
            spec.fixed[i] = base_spec_fixed[i] + (mask[i] ? qsa : 0);
            kv.fixed[i] = base_kv_fixed[i] + (mask[i] ? qsa : 0);
        }
    };
    while (qsa > 0) {
        const model::SplitCut cut = model::split_cut(cards, spec);
        if (!cut.error.empty()) break;
        std::vector<uint8_t> want_surcharge(spec.fixed.size(), 0);
        for (size_t i = 0; i < cut.first.size(); ++i) {
            const int64_t end = i + 1 < cut.first.size() ? cut.first[i + 1] : g.n_layers;
            if (end / interval == cut.first[i] / interval) want_surcharge[i] = 1;
        }
        if (want_surcharge == has_surcharge) break;
        if (!seen.insert(want_surcharge).second) {
            for (size_t i = 0; i < has_surcharge.size(); ++i)
                if (want_surcharge[i]) has_surcharge[i] = 1;
            apply_surcharge(has_surcharge);
            break;
        }
        has_surcharge = std::move(want_surcharge);
        apply_surcharge(has_surcharge);
    }
    return kv;
}

// What a card holds before its experts, by block: its layers' dense weights (the arena, the native and int8 projections,
// the 8-bit hyper-connection copies) and session; and what every card holds whatever its layers. Each card's expert cache fills what
// is left, so the cut divides these bytes.
model::SplitSpec LayerSplit::bytes(const model::GpuCards& c, model::SplitKv& kv) const {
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
    for (int64_t l = 0; l < g.n_layers; ++l)
        spec.layer.push_back(pool_l[(size_t) l] + nat_l[(size_t) l] + i8_l[(size_t) l] +
                             basalt::core::Verifier::hc8_plan_bytes([&](const std::string& n) { return block_of(n) == l; }, g));
    for (size_t i = 0; i < c.cards.size(); ++i) {
        spec.fixed.push_back(pool_sh + nat_sh + hc8_sh + (i == 0 ? kMainOtherBytes + i8_sh : 0));
        spec.room.push_back(in_.room ? in_.room(i) : 0);
    }
    kv = add_split_sessions(spec, c, g, in_.k, in_.max_context, in_.kv_floor);
    return spec;
}

bool LayerSplit::split_place(const basalt::model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    (void) err;
    in_.split_at->assign(cut.first.begin() + 1, cut.first.end());
    in_.split_devs->assign(devices.begin() + 1, devices.end());
    return true;
}

}  // namespace basalt::models::qwen4exp::engine_local
