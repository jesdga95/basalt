// src/models/museglimmer/memory_plan.cpp - the dry run of a Muse Glimmer start.
#include "models/museglimmer/model.hpp"

#include "models/museglimmer/places.hpp"

#include "basalt/adapter/adapter.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

namespace basalt::models::museglimmer {

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const bool split = req.gpus.mode == program::GpuMode::Split && ask.cards.size() > 1;
    if (ask.cards.size() != 1 && !split) {
        p.reason = "museglimmer: the dry run covers one card or a split";
        return;
    }
    struct Read {
        Pack pack;
        std::string err;
        bool ok = false;
    };
    const Read& read = ask.reads->get<Read>([&](Read& r) { r.ok = open_pack(req.paths.front(), r.pack, r.err); });
    if (!read.ok) {
        p.reason = "museglimmer: " + read.err;
        return;
    }
    Pack pack = read.pack;
    adapter::Cost adapters;
    if (!req.adapters.empty()) {
        std::string why = no_adapters(pack, req) != nullptr ? no_adapters(pack, req) : "";
        if (why.empty() && !adapter::cost(adapter_places(pack.geo), req.adapters, adapters, why)) why = "--adapter: " + why;
        if (!why.empty()) {
            p.why = why;
            return;
        }
        pack.geo.adapter_rank = std::max(1, adapters.rank);
    }
    const Geometry& g = pack.geo;
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    const KvType kv = kv_type_of(ask.kv);
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length;
    if (split) {
        if (req.vision && req.vision_device >= 0 && req.vision_device != ask.cards[0].device) {
            p.why = "museglimmer: --vision-gpu is not supported with gpu-mode split";
            return;
        }
        if (req.draft && g.draft.layers > 0 && req.drafter_gpu >= 0) {
            p.why = "museglimmer: --drafter-gpu is not supported with gpu-mode split";
            return;
        }
        plan_split_memory(ask, pack, want, kv, p);
        return;
    }
    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    const bool drafter = req.draft && g.draft.layers > 0;
    const bool drafter_off = drafter && req.drafter_gpu >= 0 && req.drafter_gpu != ask.cards[0].device;
    const bool draft_rings = drafter && !drafter_off;
    const bool kv_host_vmm = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    const int rows = verify_rows(pack, req, false);
    // the offloaded components live on their own cards, each with its own room check
    if (req.vision && req.vision_device >= 0 && req.vision_device != ask.cards[0].device) {
        vision::Geometry vg;
        std::string verr;
        const core::Json* kvmeta = pack.file.meta().get("gguf_kv");
        if (!kvmeta || !vision::read_geometry(*kvmeta, g.n_embd, g.rms_eps, vg, verr)) {
            p.why = "museglimmer: --vision: the pack has no image encoder: " + verr;
        } else {
            const uint64_t weights = vision::weights_bytes(vg);
            const uint64_t need = vision::resident_bytes(vg);
            plan_offload(p, ask, "vision", req.vision_device, weights, need > weights ? need - weights : 0);
        }
    }
    if (drafter_off && p.why.empty()) {
        const int ns = std::max(req.sessions, 1);
        const int off_rows = std::max({rows, museglimmer::window_rows(ns), kRows});
        const uint64_t need = drafter_offload_device_bytes(pack, ns, off_rows);
        const uint64_t all = drafter_card_bytes(pack), main_part = drafter_main_card_bytes(pack);
        const uint64_t weights = all > main_part ? all - main_part : 0;
        plan_offload(p, ask, "drafter", req.drafter_gpu, weights, need > weights ? need - weights : 0);
    }
    const std::optional<uint64_t> host_pinnable =
        ask.host_pinnable.has_value()
            ? ask.host_pinnable
            : (ask.host_available > 0 ? std::optional<uint64_t>{ask.host_available} : std::nullopt);
    const SingleCardPlacement pl =
        plan_single_card_placement(pack, req, want, kv, c.free, true, host_pinnable, adapters.dense, ask.cards[0].device);
    c.weights = pl.gpu_weights;
    c.reserve = pl.reserve;
    c.kv_full = pl.conv;
    p.host.pinned = pl.host_embedding;
    const uint64_t free_b = c.free > c.weights ? c.free - c.weights : 0;
    const auto need_with = [&](int alloc_slots) {
        const uint64_t sh = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq, pack.mx8, rows, kv_host_vmm, alloc_slots);
        return sh + c.reserve + c.kv_full;
    };
    const core::KvFloorShape shape = kv_floor_shape(pack, kv, want, (int) n_sess, draft_rings, rows,
                                                    core::vmm::supported() ? core::vmm::granularity() : 0, 0, -1, true, kv_host_vmm);
    const int alloc_slots = !kv_host_vmm ? 0
                          : (n_sess == 1 && prompt_aliases_two(g, want, kv)) ? 0
                          : (staging_fits(need_with(2), free_b, shape.plan, req.kv_floor) ? 2 : (n_sess == 1 ? 0 : 1));
    const uint64_t shared = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq, pack.mx8, rows, kv_host_vmm, alloc_slots);
    c.workspace = shared;
    uint64_t need = shared + c.reserve + c.kv_full;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l] && !kv_host_vmm) c.kv_per_token += 2 * cell_bytes(g, kv, false);
    if (!p.why.empty()) {
    } else if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
    } else if (c.weights > c.free) {
        p.why = "museglimmer: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (need > free_b) {
        p.why = "--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) + " MiB, " +
                std::to_string(free_b >> 20) + " MiB available; lower --max-context";
    } else {
        std::vector<model::KvFloorLaid> laid;
        p.why = model::plan_kv_floor(req.kv_floor, {{shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(want)}}, laid);
        need += laid[0].extra;
        c.kv = laid[0].bytes;
        c.kv_full = std::max(c.kv_full, c.kv);
    }
    if (p.why.empty()) {
        const uint64_t placed = attach_bytes(pack, want, kv, (int) n_sess, drafter, rows, kv_host_vmm, alloc_slots) + c.reserve;
        const uint64_t budget = free_b > placed ? free_b - placed : 0;
        const core::KvFloorPlan one{1, want, [&](int64_t q) { return shape.plan.conv(q) + kSessionGraphs; }};
        p.why = core::kv_pool_context_refusal("", one, budget);
        if (p.why.empty() && req.kv_floor != 0) {
            std::vector<model::KvFloorLaid> laid;
            p.why = model::plan_kv_floor(req.kv_floor, {{shape, budget, budget, (uint64_t) shape.plan.slots * kSessionGraphs, 0}}, laid);
        }
    }
    p.cards.push_back(c);
    p.host.available = ask.host_available;
    if (kv_host_vmm) p.host.pinned += (uint64_t) n_sess * conv_host_bytes(g, want, kv);
}

}  // namespace basalt::models::museglimmer
