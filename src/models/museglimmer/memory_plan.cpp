// src/models/museglimmer/memory_plan.cpp - the dry run of a Muse Glimmer start.
#include "models/museglimmer/model.hpp"

#include "models/museglimmer/places.hpp"

#include "basalt/adapter/adapter.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/models/context_room.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"

namespace basalt::models::museglimmer {

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const bool split = req.gpus.mode == program::GpuMode::Split && ask.cards.size() > 1;
    if (ask.cards.size() != 1 && !split) {
        p.reason = "museglimmer: the dry run covers one card or a split";
        return;
    }
    const PackRead& read = ask.reads->get<PackRead>([&](PackRead& r) { r.ok = open_pack(req.paths.front(), r.pack, r.err); });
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
        if (req.draft && g.draft.layers > 0 && req.drafter_gpu >= 0 && req.drafter_gpu != ask.cards[0].device) {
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
    if (drafter_off && pack.stq_drafter()) {
        p.why = "museglimmer: --drafter-gpu does not support the STQ_PAIR1 DFlash 2 drafter";
        return;
    }
    const bool draft_rings = drafter && !drafter_off;
    const bool vision_on_main = req.vision_device < 0 || req.vision_device == ask.cards[0].device;
    bool kv_host_vmm = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    const bool kv_auto = kv_host_vmm && req.kv_host_vmm_auto;
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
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
    // Place against the post-placement free (see kRuntimeBytes), so the embedding-spill decision matches the load.
    // An explicit host-KV start costs more before the load's re-measure (see kRuntimeKvHostBytes); `auto` starts
    // device-resident and decides spill after that re-measure, so it pays the base term here.
    const uint64_t runtime_b = kv_host_vmm && !kv_auto ? kRuntimeKvHostBytes : kRuntimeBytes;
    const uint64_t place_free = c.free > runtime_b ? c.free - runtime_b : 0;
    if (kv_auto) {   // plan()'s chunk, beside the weights without the token table where the RAM can hold it
        SingleCardPlacement lean = plan_auto_placement(pack, req, want, kv, place_free, true, host_pinnable, adapters.dense, ask.cards[0].device);
        if (const TensorRef* t = pack.find("token_embd.weight")) lean.try_map_embedding(*t, host_pinnable);
        const uint64_t w = lean.gpu_weights;
        const uint64_t spare = (uint64_t) program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib,
                                                                        models::kMuseglimmerReserve.mib, 0).mib * kMiB;
        pack.geo.chunk = auto_chunk(pack, req, want, kv, gran, rows, spare, place_free > w ? place_free - w : 0, ask.cards[0].device);
    }
    const SingleCardPlacement pl =
        kv_auto ? plan_auto_placement(pack, req, want, kv, place_free, true, host_pinnable, adapters.dense, ask.cards[0].device)
                : plan_single_card_placement(pack, req, want, kv, place_free, true, host_pinnable, adapters.dense, ask.cards[0].device);
    c.weights = pl.gpu_weights;
    c.reserve = pl.reserve;
    c.kv_full = pl.conv;
    c.runtime = runtime_b;
    p.host.pinned = pl.host_embedding;
    // Size the verdict against the post-placement free the load refuses against (see kRuntimeBytes).
    const uint64_t free_b = place_free > c.weights ? place_free - c.weights : 0;
    if (kv_auto) {   // plan()'s choice: every cell in VRAM, else the mixed layout
        kv_host_vmm = !device_kv_fits(kv_floor_shape(pack, kv, want, (int) n_sess, draft_rings, rows, gran), req.kv_floor, pl.workspace,
                                      pl.reserve, pl.conv, free_b);
        if (kv_host_vmm) {
            if (vision_on_main)
                c.reserve = pl.reserve - vision_room(pack, req.vision, drafter) + vision_room(pack, req.vision, drafter, want);
            c.kv_full = kSessionOwn + conv_bytes(g, want, kv, draft_rings, rows, true);
        }
    }
    const auto need_with = [&](int alloc_slots) {
        const uint64_t sh = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.stq_trunk(), pack.mx8, rows, kv_host_vmm,
                                         alloc_slots, false, false, pack.stq_drafter(), pack.drafter_blas);
        return sh + c.reserve + c.kv_full;
    };
    core::KvFloorShape shape = kv_floor_shape(pack, kv, want, (int) n_sess, draft_rings, rows, gran, 0, -1, true, kv_host_vmm);
    const int alloc_slots = !kv_host_vmm ? 0
                          : (n_sess == 1 && prompt_aliases_two(g, want, kv)) ? 0
                          : (staging_fits(need_with(2), free_b, shape.plan, req.kv_floor) ? 2 : (n_sess == 1 ? 0 : 1));
    const uint64_t shared = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.stq_trunk(), pack.mx8, rows, kv_host_vmm,
                                         alloc_slots, false, false, pack.stq_drafter(), pack.drafter_blas);
    c.workspace = shared;
    const uint64_t need = shared + c.reserve + c.kv_full;
    const int globals = global_layers(g);
    int spilled = kv_host_vmm ? globals : 0;
    if (!p.why.empty()) {
    } else if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
    } else if (c.weights > c.free) {
        p.why = "museglimmer: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (need > free_b) {
        p.why = models::context_room_refusal(want, need, c.reserve, free_b);
    } else {
        std::vector<uint8_t> host_layer;
        std::vector<core::KvFloorShape> shapes;
        uint64_t extra = 0;
        const uint64_t base = shape.plan.conv(want);
        const bool vision_here = req.vision && vision_on_main;
        const uint64_t room = kv_host_vmm && vision_here ? vision_room(pack, req.vision, drafter, want) : 0;   // in c.reserve
        spilled -= assign_host_vmm_layers(pack, want, kv, drafter, rows, gran, (int) n_sess, free_b, need,
                                          least_spare(c.reserve - room, vision_here, room), req.kv_floor, kv_host_vmm, kv_auto,
                                          host_layer, shape, shapes, extra, p.why);
        c.kv = req.kv_floor != 0 ? shape.plan.bytes(req.kv_floor) : 0;
        c.kv_full = std::max(c.kv_full + shape.plan.conv(want) - base, c.kv);   // with the global layers that stay in VRAM
    }
    c.kv_per_token = (uint64_t) (globals - spilled) * 2 * cell_bytes(g, kv, false);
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
    p.host.pinned += n_sess * (uint64_t) spilled * 2 * cell_bytes(g, kv, false) * (uint64_t) want;
    if (kv_host_vmm) p.host.pinned += n_sess * conv_host_bytes(g, want, kv);
}

}  // namespace basalt::models::museglimmer
