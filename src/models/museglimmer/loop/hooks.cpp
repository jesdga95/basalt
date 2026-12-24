// src/models/museglimmer/loop/hooks.cpp - Muse Glimmer's hooks into the shared looped adapter.  See
// include/basalt/models/museglimmer/loop_hooks.hpp.
#include "basalt/models/museglimmer/loop_hooks.hpp"

#include "basalt/model/loop/checkpoint.hpp"
#include "basalt/model/loop/schedule.hpp"
#include "models/museglimmer/model.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

namespace basalt::models::museglimmer {
namespace {

// The core layers of [lb, le) that are window (`window`) or global ones.
int64_t core_layers(const Geometry& g, const model::loop::Config& c, int64_t lb, int64_t le, bool window) {
    int64_t n = 0;
    const int64_t l0 = std::max<int64_t>(lb, c.core_lb), l1 = std::min<int64_t>(le, c.core_le);
    for (int64_t l = l0; l < l1; ++l) n += (g.swa[(size_t) l] == window) ? 1 : 0;
    return n;
}

model::loop::Config config_of(const LoopAdapter* a) { return a != nullptr ? a->config() : model::loop::Config{}; }

}  // namespace

model::loop::ModelSpec loop_model_spec(const Geometry& g) {
    model::loop::ModelSpec s;
    s.n_layers = g.n_layers;
    s.n_embd = g.n_embd;
    s.hc = 1;
    s.min_core_lb = 4;
    s.max_core_le = 48;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, F = g.n_ff;
    const int64_t in_of[kLoopTargets] = {E, E, E, qd, E, E, F, E};
    const int64_t out_of[kLoopTargets] = {qd, kd, kd, E, F, F, E, qd};
    for (int k = 0; k < kLoopTargets; ++k) s.targets.push_back({kLoopTargetNames[k], in_of[k], out_of[k]});
    s.target_at = [g](int64_t layer, int t) {
        return layer >= 0 && layer < g.n_layers && t >= 0 && t < kLoopTargets;
    };
    s.nonzero_lora = true;   // the model's hooks apply LoRAs
    return s;
}

bool loop_runs(const LoopAdapter* a, int64_t lb, int64_t le) {
    return a != nullptr && model::loop::runs(a->config(), lb, le);
}

int64_t loop_slot(const Geometry& g, const model::loop::Config& c, int64_t layer, int pass) {
    if (layer < 0 || layer >= g.n_layers || pass < 0) return -1;
    if (pass == 0) return layer;
    if (!c.on() || !c.in_core(layer)) return -1;
    return g.n_layers + (int64_t) (pass - 1) * c.core_len() + (layer - c.core_lb);
}

int64_t loop_extra_global(const Geometry& g, const model::loop::Config& c, int64_t lb, int64_t le) {
    return model::loop::runs(c, lb, le) ? (int64_t) (c.passes - 1) * core_layers(g, c, lb, le, false) : 0;
}

int64_t loop_extra_window(const Geometry& g, const model::loop::Config& c, int64_t lb, int64_t le) {
    return model::loop::runs(c, lb, le) ? (int64_t) (c.passes - 1) * core_layers(g, c, lb, le, true) : 0;
}

int64_t loop_extra_global(const Geometry& g, const LoopAdapter* a, int64_t lb, int64_t le) {
    return a != nullptr ? loop_extra_global(g, a->config(), lb, le) : 0;
}

int64_t loop_extra_window(const Geometry& g, const LoopAdapter* a, int64_t lb, int64_t le) {
    return a != nullptr ? loop_extra_window(g, a->config(), lb, le) : 0;
}

void loop_extra_cells(const Geometry& g, KvType kv, const model::loop::Config& c, int64_t lb, int64_t le,
                      std::vector<uint64_t>& full, std::vector<uint64_t>& ring) {
    if (!model::loop::runs(c, lb, le)) return;
    // slot order: pass p then core layer l, so the slot n_layers + (p - 1) * CL + (l - core_lb) increases
    for (int p = 1; p < c.passes; ++p)
        for (int64_t l = std::max<int64_t>(lb, c.core_lb); l < std::min<int64_t>(le, c.core_le); ++l) {
            const bool window = g.swa[(size_t) l];
            const uint64_t cell = (uint64_t) kv_cell_bytes(layer_kv(kv, window), g.n_kv, g.hd);
            std::vector<uint64_t>& to = window ? ring : full;
            to.push_back(cell);
            to.push_back(cell);
        }
}

void loop_extra_cells(const Geometry& g, KvType kv, const LoopAdapter* a, int64_t lb, int64_t le,
                      std::vector<uint64_t>& full, std::vector<uint64_t>& ring) {
    loop_extra_cells(g, kv, config_of(a), lb, le, full, ring);
}

uint64_t loop_extra_bytes(const Geometry& g, KvType kv, const model::loop::Config& c, int64_t lb, int64_t le,
                          int64_t context) {
    std::vector<uint64_t> full, ring;
    loop_extra_cells(g, kv, c, lb, le, full, ring);
    uint64_t n = 0;
    for (const uint64_t cell : full) n += cell * (uint64_t) context;
    for (const uint64_t cell : ring) n += cell * (uint64_t) ring_cells(g);
    return n;
}

uint64_t loop_extra_bytes(const Geometry& g, KvType kv, const LoopAdapter* a, int64_t lb, int64_t le, int64_t context) {
    return loop_extra_bytes(g, kv, config_of(a), lb, le, context);
}

std::vector<LoopStep> loop_steps(const Geometry& g, const LoopAdapter* a, int64_t lb, int64_t le) {
    const model::loop::Config c = config_of(a);
    const std::vector<model::loop::Visit> visits = model::loop::schedule(c, lb, le);
    std::vector<LoopStep> steps;
    steps.reserve(visits.size());
    for (const model::loop::Visit& v : visits) {
        LoopStep s;
        static_cast<model::loop::Visit&>(s) = v;
        s.kv_slot = loop_slot(g, c, v.layer, v.pass);
        steps.push_back(s);
    }
    return steps;
}

std::vector<int64_t> loop_store_slots(const Geometry& g, const LoopAdapter* a) {
    std::vector<int64_t> slots;
    if (a == nullptr) return slots;
    const model::loop::Config& c = a->config();
    if (!model::loop::runs(c, 0, g.n_layers)) return slots;
    for (int p = 1; p < c.passes; ++p)
        for (int64_t l = c.core_lb; l < c.core_le; ++l)
            if (!g.swa[(size_t) l]) slots.push_back(loop_slot(g, c, l, p));
    return slots;
}

bool loop_decode_slice(const Geometry& g, int target, LoopSlice& out) {
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, F = g.n_ff;
    switch (target) {
        case kLoopQ: out = {LoopProduct::qgkv, 0, qd}; return true;
        case kLoopK: out = {LoopProduct::qgkv, 2 * qd, kd}; return true;
        case kLoopV: out = {LoopProduct::qgkv, 2 * qd + kd, kd}; return true;
        case kLoopAttnGate: out = {LoopProduct::qgkv, qd, qd}; return true;
        case kLoopO: out = {LoopProduct::o, 0, E}; return true;
        case kLoopGate: out = {LoopProduct::gate, 0, F}; return true;
        case kLoopUp: out = {LoopProduct::up, 0, F}; return true;
        case kLoopDown: out = {LoopProduct::down, 0, E}; return true;
        default: return false;
    }
}

bool loop_checkpoint_read(const std::string& path, int passes, const Geometry& g, model::loop::Checkpoint& ck,
                          std::string& err) {
    return model::loop::read_checkpoint(path, passes, loop_model_spec(g), ck, err);
}

int loop_device(const model::loop::Config& c, const std::vector<int>& first, const std::vector<int>& devices,
                int64_t n_layers) {
    const int s = model::loop::core_stage(c, first, n_layers);
    return s > 0 && (size_t) s < devices.size() ? devices[(size_t) s] : -1;
}

bool loop_adapter_upload(const model::loop::Checkpoint& ck, LoopAdapter& a, std::string& summary, std::string& err) {
    if (!a.upload(ck, err)) return false;
    summary = ck.summary();
    if (a.on()) {
        char mib[48];
        std::snprintf(mib, sizeof mib, ", %.0f MiB", (double) a.bytes() / (1 << 20));
        summary += mib;
    }
    return true;
}

std::string loop_identity_words(const model::loop::Config& c) {
    return c.on() ? "loop " + std::to_string(c.identity) : std::string();
}

std::string loop_identity_words(const LoopAdapter* a) {
    return a != nullptr ? loop_identity_words(a->config()) : std::string();
}

}  // namespace basalt::models::museglimmer
