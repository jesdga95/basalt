// src/models/museglimmer/split.cpp - see split.hpp.
#include "models/museglimmer/split.hpp"

#include "models/museglimmer/model.hpp"
#include "models/museglimmer/places.hpp"

#include "basalt/adapter/adapter.hpp"
#include "basalt/adapter/cuts.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/card_link.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace basalt::models::museglimmer {


int CardCut::card_of(int l) const {
    int c = 0;
    while (c + 1 < cards() && l >= first[(size_t) c + 1]) ++c;
    return c;
}

model::SplitSpec split_spec_of(const Pack& pack, int64_t context, KvType kv, const model::GpuCards& cards, uint64_t main_fixed,
                               uint64_t card_fixed, uint64_t reserve, bool kv_host_vmm) {
    const Geometry& g = pack.geo;
    model::SplitSpec s;
    s.layer = packed_layer_weight_bytes(pack);
    for (int l = 0; l < g.n_layers; ++l) {
        const bool ring = g.swa[(size_t) l];
        if (!ring && kv_host_vmm) continue;
        const uint64_t cell = ((uint64_t) kv_cell_bytes(layer_kv(kv, ring), g.n_kv, g.hd) + 15) & ~(uint64_t) 15;
        s.layer[(size_t) l] += 2 * cell * (ring ? (uint64_t) ring_cells(g) : (uint64_t) context);
    }
    for (size_t i = 0; i < cards.cards.size(); ++i) {
        s.fixed.push_back(card_fixed + (i == 0 ? main_fixed : 0));
        const uint64_t keep = i == 0 ? reserve : kSplitMargin;
        const uint64_t free = cards.cards[i].free;
        s.room.push_back(free > keep ? free - keep : 0);
    }
    return s;
}

// ---- the model's side of the split (model.hpp): the hooks, each card's fit and its pool

namespace {

constexpr int64_t kStageCells = 0;   // Split inference never expands the prompt's K and V buffers.
constexpr uint64_t kCardSlack = 256 * kMiB;   // a card's cuBLAS handle and what its first launches load

uint64_t split_runtime(int sessions) {
    return kCardSlack + (uint64_t) std::max(sessions, 1) * kSessionGraphs;
}

// The main card's own part: the embedding, the head, the final norm and the drafter when it runs (the image encoder's
// weights are not on the card: the tower is staged in RAM), the head's scratch and the side scratch beyond a later
// card's, every session's own buffers and fixed region, and the image encoder's room beyond the prompt path's buffers it
// borrows.
uint64_t main_fixed_bytes(const Pack& pack, KvType kv, int sessions, bool vision, bool draft, uint64_t gran,
                          int rows, int64_t stage_cells, bool kv_host_vmm, int kv_stage_slots, bool pipe = false) {
    const Geometry& g = pack.geo;
    uint64_t n = 0;
    for (const char* t : {"token_embd.weight", "token_embd.scale", "output.weight", "output.scale"})
        if (const TensorRef* r = pack.find(t)) n += core::cuda_malloc_bytes(r->bytes);
    if (draft) n += drafter_card_bytes(pack);
    n += core::cuda_malloc_bytes((uint64_t) g.n_embd * 4);   // the final norm's factors
    const size_t kv_stage = kv_host_vmm ? (size_t) stage_cells * (size_t) kv_cell_bytes(kv, g.n_kv, g.hd) : 0;
    const uint64_t all = attach_bytes(pack, stage_cells, kv, sessions, draft, rows, kv_host_vmm, kv_stage_slots, !vision, true);
    const uint64_t later = later_card_bytes(g, sessions, draft, pack.stq_trunk(), pack.mx8, rows, stage_cells, kv_stage,
                                            kv_stage_slots, pack.stq_drafter(), pack.drafter_blas);
    n += all > later ? all - later : 0;
    if (pipe) n += split_pipe_bytes(g, sessions, draft, pack.mx8, pack.stq_drafter());
    n += core::kv_pages(pool_fixed_bytes(g, draft, rows), gran);
    return n + vision_room(pack, vision, draft, stage_cells, true);
}

// What every card holds whatever its layers: its scratch, prompt path, rotary tables, cuBLAS, each slot's graphs and
// VMM page rounding for its full and ring KV ranges.
uint64_t card_fixed_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool draft, bool has_stq, bool mx8,
                          uint64_t gran, int rows, int64_t stage_cells, bool kv_host_vmm, int kv_stage_slots,
                          bool has_stq_drafter, bool drafter_blas) {
    const size_t kv_stage = kv_host_vmm ? (size_t) context * (size_t) kv_cell_bytes(kv, g.n_kv, g.hd) : 0;
    return later_card_bytes(g, sessions, draft, has_stq, mx8, rows, stage_cells, kv_stage, kv_stage_slots,
                            has_stq_drafter, drafter_blas) +
           core::cuda_malloc_bytes((uint64_t) rope_lo_floats(g.hd) * 4) +
           core::cuda_malloc_bytes((uint64_t) rope_hi_floats(g.hd, context) * 4) + split_runtime(sessions) + 2 * gran;
}

model::SplitSpec split_space(const Pack& pack, const model::LoadRequest& req, int64_t want, KvType kv,
                             const model::GpuCards& cards, int rows) {
    const int n = std::max(req.sessions, 1);
    const bool draft = req.draft && pack.geo.draft.layers > 0;
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    const bool host = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    const int64_t cells = host ? want : kStageCells;
    const int slots = host ? 1 : 0;
    const bool pipe = cards.cards.size() == 2 && !cards.diag_same;
    const uint64_t main = main_fixed_bytes(pack, kv, n, req.vision, draft, gran, rows, cells, host, slots, pipe);
    const uint64_t card = card_fixed_bytes(pack.geo, want, kv, n, draft, pack.stq_trunk(), pack.mx8, gran, rows, cells,
                                           host, slots, pack.stq_drafter(), pack.drafter_blas);
    return split_spec_of(pack, want, kv, cards, main, card, split_main_reserve(req), host);
}

bool apply_adapter_cuts(const Pack& pack, const model::LoadRequest& req, const model::GpuCards& cards,
                        const model::SplitSpec& base, model::SplitSpec& spec, std::string& err) {
    if (req.adapters.empty()) return true;
    const Geometry& g = pack.geo;
    for (int pass = 0; pass < 3; ++pass) {
        const model::SplitCut cut = model::split_cut(cards, spec);
        if (!cut.error.empty()) break;
        std::vector<adapter::CardRange> ranges;
        for (size_t i = 0; i < cut.first.size(); ++i)
            ranges.push_back({cards.cards[i].device, cut.first[i], i + 1 < cut.first.size() ? cut.first[i + 1] : g.n_layers});
        std::vector<uint64_t> per_card;
        if (!adapter::cost_for_cuts(adapter_places(g), req.adapters, ranges, per_card, err)) return false;
        for (size_t i = 0; i < per_card.size() && i < spec.fixed.size(); ++i) spec.fixed[i] = base.fixed[i] + per_card[i];
        const model::SplitCut next = model::split_cut(cards, spec);
        if (next.error.empty() && next.first == cut.first) break;
    }
    return true;
}

}  // namespace

uint64_t split_main_reserve(const model::LoadRequest& req) {
    return (uint64_t) program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0).mib * kMiB;
}

int split_verify_rows(const Pack& pack, const model::LoadRequest& req, int64_t want, KvType kv, model::GpuCards& cards) {
    const int rows = verify_rows(pack, req, true);
    if (rows == kRows) return kRows;
    const model::SplitSpec base_raw = split_space(pack, req, want, kv, cards, kRows);
    model::SplitSpec base_spec = base_raw;
    std::string err;
    (void) apply_adapter_cuts(pack, req, cards, base_raw, base_spec, err);
    const auto base = model::split_cut(cards, base_spec);
    if (!base.error.empty()) return kRows;
    // More fixed scratch on the main card can round the same gpu-share to a different layer.
    // Size the wider buffers at the original boundary. An automatic cut stays free to retry.
    auto at = cards;
    if (!cards.given.empty()) at.diag_cut = base.first[1];
    const model::SplitSpec wide_raw = split_space(pack, req, want, kv, cards, rows);
    model::SplitSpec wide_spec = wide_raw;
    err.clear();
    (void) apply_adapter_cuts(pack, req, at, wide_raw, wide_spec, err);
    const auto wide = model::split_cut(at, wide_spec);
    if (!wide.error.empty() || wide.first != base.first) return kRows;
    cards.diag_cut = at.diag_cut;
    return rows;
}

model::SplitSpec MuseGlimmerModel::split_spec(const model::GpuCards& c) const {
    const model::SplitSpec base = split_space(pack_, flags_, split_want_, kv_, c, split_rows_);
    model::SplitSpec spec = base;
    std::string err;
    if (!apply_adapter_cuts(pack_, flags_, c, base, spec, err)) return base;
    return spec;
}

bool MuseGlimmerModel::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string&) {
    cut_.first = cut.first;
    cut_.devices = devices;
    cut_.n_layers = pack_.geo.n_layers;
    // every card divides its products' work as the main card does, so a row's bits are the main card's (the window
    // products' K slices, any kernel planned by the SM count)
    kernels::wgemm::plan_device(devices[0]);
    core::plan_sms_device(devices[0]);
    int tried = 0;
    core::enable_peer_access((int) flags_.gpus.cards.size(), tried);
    return true;
}

std::string MuseGlimmerModel::split_part(size_t card) const {
    if (card != 0) return {};
    return "embedding, head" + std::string(vis_.staged() ? ", image encoder's room" : "");
}

// Each card's fit at the context once the weights are on: what it still allocates (the main card its shared scratch, the
// sessions' own buffers and the encoder's room; a later card its scratch and prompt path) and one conversation's cells
// of its layers, past its spare (the main card's reserve, less what staging the encoder left on it; a later card's
// margin). Then each card's KV floor.
model::Result MuseGlimmerModel::split_fit(int64_t want, uint64_t vision_extra, uint64_t vision_modules, SplitFitMiss* miss) {
    if (miss) *miss = {};
    const Geometry& g = pack_.geo;
    const int n_sess = std::max(flags_.sessions, 1);
    const int rows = verify_rows();
    const uint64_t asked = split_main_reserve(flags_);
    const uint64_t reserve = asked > vision_modules ? asked - vision_modules : 0;   // [vision]
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (flags_.kv_floor != 0 && gran == 0)
        return {model::Status::Error, "museglimmer: --kv-pool " + core::kv_floor_text(flags_.kv_floor) + " needs the driver's virtual memory management"};
    kv_floor_ = flags_.kv_floor;
    card_spare_ = reserve;
    pool_spares_.clear();
    floor_shapes_.clear();
    std::vector<model::KvFloorAt> at;
    const int stage_slots = kv_host_vmm_ ? 1 : 0;
    kv_alias_prompt_ = false;
    kv_stage_slots_ = stage_slots;
    for (int c = 0; c < cut_.cards(); ++c) {
        size_t free_b = 0, total_b = 0;
        {
            const core::OnDevice on(device_of(c));
            core::gpu_mem_info(&free_b, &total_b);
        }
        const uint64_t spare = c == 0 ? reserve + vision_extra : kSplitMargin;
        const uint64_t pipe = cut_.cards() == 2 && device_of(0) != device_of(1)
                                  ? split_pipe_bytes(g, n_sess, has_drafter(), pack_.mx8, pack_.stq_drafter()) : 0;
        // on one device (--diag-gpu-same) every card's part comes out of the same free memory
        const int64_t stage_cells = kv_host_vmm_ ? want : kStageCells;
        const size_t kv_stage = kv_host_vmm_ ? (size_t) want * (size_t) kv_cell_bytes(kv_, g.n_kv, g.hd) : 0;
        uint64_t taken = 0;
        for (int k = 0; k < c; ++k)
            if (device_of(k) == device_of(c))
                taken += floor_shapes_[(size_t) k].plan.conv(want) +
                         (k == 0 ? shared_bytes(g, stage_cells, kv_, n_sess, has_drafter(), pack_.stq_trunk(), pack_.mx8, rows,
                                                kv_host_vmm_, stage_slots, !flags_.vision, true, pack_.stq_drafter(),
                                                pack_.drafter_blas) +
                                       pipe
                                 : later_card_bytes(g, n_sess, has_drafter(), pack_.stq_trunk(), pack_.mx8, rows, stage_cells,
                                                    kv_stage, stage_slots, pack_.stq_drafter(), pack_.drafter_blas));
        core::KvFloorShape shape = kv_floor_shape(pack_, kv_, want, n_sess, has_drafter(), rows, gran, cut_.begin(c),
                                                  cut_.end(c), c == 0, kv_host_vmm_);
        shape.label = "CUDA" + std::to_string(device_of(c));
        const uint64_t own =
            c == 0 ? shared_bytes(g, stage_cells, kv_, n_sess, has_drafter(), pack_.stq_trunk(), pack_.mx8, rows, kv_host_vmm_,
                                  stage_slots, !flags_.vision, true, pack_.stq_drafter(), pack_.drafter_blas) +
                         pipe
                   : later_card_bytes(g, n_sess, has_drafter(), pack_.stq_trunk(), pack_.mx8, rows, stage_cells, kv_stage,
                                      stage_slots, pack_.stq_drafter(), pack_.drafter_blas) +
                         kCardSlack;
        const uint64_t need = own + spare + shape.plan.conv(want) + taken;
        if (need > free_b) {
            if (miss) *miss = {c, need, free_b};
            const std::string& label = flags_.gpus.cards[(size_t) c].label;
            return {model::Status::Error,
                    core::refuse_settings("gpu-mode split: --max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) +
                                          " MiB on " + label + " (layers " + std::to_string(cut_.begin(c)) + "-" + std::to_string(cut_.end(c) - 1) +
                                          "), " + std::to_string(free_b >> 20) + " MiB available; lower --max-context or set gpu-share")};
        }
        at.push_back({shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(want)});
        pool_spares_.push_back(spare);
        floor_shapes_.push_back(shape);
    }
    std::vector<model::KvFloorLaid> laid;
    if (const std::string e = model::plan_kv_floor(flags_.kv_floor, at, laid); !e.empty()) return {model::Status::Error, e};
    floor_extras_.clear();
    for (const model::KvFloorLaid& l : laid) floor_extras_.push_back(l.extra);
    floor_shape_ = floor_shapes_[0];
    ctx_ = want;
    basalt::log::info("basalt museglimmer", "weights: %.2f GiB of %s over %d cards; context %lld x %d sessions",
                      (double) weight_bytes_ / (double) (1ull << 30),
                      pack_.stq_trunk() ? "STQ_PAIR1 + NVFP4" : pack_.mx8 ? "MXFP8" : "NVFP4 as the release stores them", cut_.cards(),
                      (long long) ctx_, n_sess);
    return {};
}

// The dry run of a split (memory_plan.hpp): the cut from the cards' free memory, each card's layers with their cells.
void plan_split_memory(const model::MemoryAsk& ask, const Pack& pack, int64_t want, KvType kv, model::MemoryPlan& p) {
    const Geometry& g = pack.geo;
    const int n = std::max(ask.req.sessions, 1);
    model::GpuCards cards = ask.req.gpus;
    if (n > 1 && cards.cards.size() == 2) cards.main_first = false;
    for (size_t i = 0; i < cards.cards.size() && i < ask.cards.size(); ++i) cards.cards[i].free = ask.cards[i].free;
    const uint64_t reserve = split_main_reserve(ask.req);
    const bool draft = ask.req.draft && g.draft.layers > 0;
    const int rows = split_verify_rows(pack, ask.req, want, kv, cards);
    const bool kv_host_vmm = ask.req.kv_host_vmm && core::vmm::host_granularity() > 0;
    const int64_t stage_cells = kv_host_vmm ? want : kStageCells;
    const size_t kv_stage = kv_host_vmm ? (size_t) want * (size_t) kv_cell_bytes(kv, g.n_kv, g.hd) : 0;
    const int stage_slots = kv_host_vmm ? 1 : 0;
    const bool pipe_on = cards.cards.size() == 2 && !cards.diag_same;
    const uint64_t pipe = pipe_on ? split_pipe_bytes(g, n, draft, pack.mx8, pack.stq_drafter()) : 0;
    model::SplitSpec spec = split_space(pack, ask.req, want, kv, cards, rows);
    model::SplitKv sk;
    for (int l = 0; l < g.n_layers; ++l) {
        const bool ring = g.swa[(size_t) l];
        const uint64_t cell = ((uint64_t) kv_cell_bytes(layer_kv(kv, ring), g.n_kv, g.hd) + 15) & ~(uint64_t) 15;
        const uint64_t at = (!ring && kv_host_vmm) ? 0 : 2 * cell * (ring ? (uint64_t) ring_cells(g) : (uint64_t) want);
        sk.layer.push_back(at);
        sk.layer_full.push_back(at);
        sk.layer_token.push_back((ring || kv_host_vmm) ? 0 : 2 * cell);
    }
    sk.fixed = {pool_fixed_bytes(g, draft, rows)};
    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
        return;
    }
    // Adapter factors live on the card that runs their place, so their bytes move the cut they depend on: re-cut
    // with each card's factor bytes in its fixed until the cut is stable (the ad_z scratch is already in `fixed`
    // through adapter_rank; this adds the factors themselves, per card from its actual layer range).
    if (!ask.req.adapters.empty()) {
        const model::SplitSpec base = spec;
        std::string err;
        if (!apply_adapter_cuts(pack, ask.req, cards, base, spec, err)) {
            p.why = "--adapter: " + err;
            p.cards.clear();
            return;
        }
    }
    model::plan_split(cards, ask.cards, spec, sk, p);
    for (size_t i = 0; i < p.cards.size(); ++i) {
        model::CardMemory& m = p.cards[i];
        // The cut already includes each card's runtime. Break it out of the total just like the scratch.
        m.runtime = std::min(split_runtime(n), m.weights);
        m.weights -= m.runtime;
        m.reserve = i == 0 ? reserve + vision_room(pack, ask.req.vision, draft, stage_cells, true) : kSplitMargin;
        const uint64_t ws = i == 0 ? attach_bytes(pack, stage_cells, kv, n, draft, rows, kv_host_vmm, stage_slots,
                                                  !ask.req.vision, true) + pipe
                                   : later_card_bytes(g, n, draft, pack.stq_trunk(), pack.mx8, rows, stage_cells, kv_stage,
                                                      stage_slots, pack.stq_drafter(), pack.drafter_blas);
        m.workspace = std::min(ws, m.weights);
        m.weights -= m.workspace;
    }
    p.host.available = ask.host_available;
    if (kv_host_vmm) {
        for (int l = 0; l < g.n_layers; ++l)
            if (!g.swa[(size_t) l]) p.host.pinned += (uint64_t) n * 2 * (uint64_t) kv_cell_bytes(kv, g.n_kv, g.hd) * (uint64_t) want;
    }
}

}  // namespace basalt::models::museglimmer
