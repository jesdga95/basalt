// src/models/gemma4/placement.cpp - price the layer boundary and open the expert tiers on their owning cards.
#include "models/gemma4/model.hpp"
#include "models/gemma4/experts.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/model/pack_json.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::models::gemma4 {
namespace {

// per-slot streams, events and the sampling history scratch beside the buffers attach_bytes and the KV pool count
constexpr uint64_t kSessionDriverBytes = 1ull << 20;
constexpr uint64_t kMiB = 1ull << 20;

uint64_t rope_device_bytes(const Geometry& g, int64_t context) {
    uint64_t bytes = 0;
    for (int hd : {g.hd_swa, g.hd_full})
        bytes += core::cuda_malloc_bytes(rope_lo_floats(hd) * sizeof(float)) +
                 core::cuda_malloc_bytes(rope_hi_floats(hd, context) * sizeof(float));
    return bytes;
}

bool expert_homes_fit(const ExpertRoom& room, int n_expert, int homes, uint64_t room_bytes) {
    return (uint64_t) homes * room.one_each + expert_stage_reserve(room.slot, n_expert - homes) <= room_bytes;
}

// The fixed allocations split_spec prices per card, from the pack's tensor table and the start's flags (the same
// allocations plan() makes): layer weights in `prefix`, the head, output norm, drafter, rotary tables, small vectors,
// the VRAM embedding, and the slots' per-card buffers.
struct DeviceTensorBytes {
    std::vector<uint64_t> prefix;
    std::array<uint64_t, 2> fixed{};
};

DeviceTensorBytes device_tensor_bytes(const Pack& pack, const Geometry& g, int64_t context, bool drafter, bool embd_vram,
                                      bool diag_same, const std::array<uint64_t, 2>& gran, int sessions) {
    DeviceTensorBytes out;
    out.prefix.assign((size_t) g.n_layers + 1, 0);
    const uint64_t embd = embd_vram ? core::cuda_malloc_bytes((uint64_t) g.n_vocab * g.n_embd * 2) : 0;
    const uint64_t rope = rope_device_bytes(g, context);
    const uint64_t ones = core::cuda_malloc_bytes((uint64_t) g.n_embd * sizeof(float));
    const uint64_t cut_norm = core::cuda_malloc_bytes((uint64_t) g.n_embd * sizeof(float));
    out.fixed = {rope + ones + cut_norm + embd,
                 rope + (g.moe() ? ones : 0) + (drafter && !diag_same ? embd : 0)};
    // Owned buffers exclude the driver's pages for small allocations and the slots' streams and events. The request's
    // sampling buffers (HeadDraws) live on the main card once a request sets a bias or redraws with a mask.
    for (int part = 0; part < 2; ++part) out.fixed[part] += 4 * gran[part] + (uint64_t) sessions * kSessionDriverBytes;
    out.fixed[0] += (uint64_t) sessions * core::HeadDraws::persistent_bytes(g.n_vocab);
    for (const auto& [name, t] : pack.tensors) {
        const int l = model::pack_json::tensor_layer(name);
        const uint64_t bytes = core::cuda_malloc_bytes(t.bytes);
        if (l >= 0 && l < g.n_layers) out.prefix[(size_t) l + 1] += bytes;
        else if (name == "output_norm.weight" || (drafter && name.starts_with("assistant."))) out.fixed[1] += bytes;
        else if (name == "output.weight" || name == "output.scale") out.fixed[0] += bytes;
    }
    for (int l = 0; l < g.n_layers; ++l) out.prefix[(size_t) l + 1] += out.prefix[(size_t) l];
    return out;
}

}  // namespace

uint64_t expert_stage_bytes(uint64_t slot, int experts) {
    return experts > 0 ? 2ull * (uint64_t) experts * slot + 4096 : 0;
}

uint64_t expert_stage_reserve(uint64_t slot, int experts) {
    return experts > 0 ? 2ull * (uint64_t) experts * slot : 0;
}

uint64_t expert_placed_bytes(const ExpertRoom& room, int n_expert, int n_used, int homes, bool ram) {
    const int h = std::clamp(homes, 0, n_expert);
    const uint64_t stage = expert_stage_bytes(room.slot, n_expert - h);
    uint64_t placed = (uint64_t) h * room.one_each + (stage ? core::cuda_malloc_bytes(stage) : 0);
    if (ram && room.slot) {
        const uint64_t all = expert_stage_bytes(room.slot, n_expert);
        placed = std::min(placed, (uint64_t) n_used * room.one_each + (all ? core::cuda_malloc_bytes(all) : 0));
    }
    return placed;
}

Gemma4Model::RangeBudget Gemma4Model::range_budget(int part, int cut, bool wide, int device) const {
    const int lo = part == 0 ? 0 : cut, hi = part == 0 ? cut : geo().n_layers;
    const bool drafter = part == 1 && flags_.spec >= 2 && geo().drafter.present;
    RangeBudget b;
    b.floor = kv_floor_shape(pack_, kv_, drafter, ctx_, sessions(), gran_[part], lo, hi, part == 0);
    b.floor.label = "CUDA" + std::to_string(device);   // the physical card, not the logical part
    b.work = attach_bytes(pack_, n_ff_pad_, mlp_nvfp4_, ctx_, kv_, mxfp8_experts_, drafter, sessions(), lo, hi,
                          part == 0, gemma4::window_rows(sessions(), wide), false) + pool_spare_[part];
    if (geo().moe()) b.work += TierExperts::device_bytes(hi - lo, geo().n_expert);
    const uint64_t floor = b.floor.plan.bytes(kv_floor_), one = b.floor.plan.conv(ctx_);
    b.extra = floor > one ? floor - one : 0;
    return b;
}

model::SplitSpec Gemma4Model::split_spec(const model::GpuCards& cards) const {
    const Geometry& g = geo();
    const bool drafter = flags_.spec >= 2 && g.drafter.present;
    const int homes = flags_.diag_tier_vram >= 0 ? std::min(flags_.diag_tier_vram, g.n_expert) : g.n_expert;
    const bool automatic = cards.diag_cut == 0 && cards.given.empty();
    int last_swa = -1, last_full = -1;
    for (int l = 0; l < g.n_layers; ++l) (g.swa[(size_t) l] ? last_swa : last_full) = l;
    const int max_cut = drafter ? std::min(last_swa, last_full) : g.n_layers - 1;
    const DeviceTensorBytes tensors = device_tensor_bytes(pack_, g, ctx_, drafter, embd_vram_, cards.diag_same, gran_, sessions());
    const std::vector<uint64_t>& prefix = tensors.prefix;
    const std::array<uint64_t, 2>& fixed = tensors.fixed;
    struct Boundary {
        std::array<RangeBudget, 2> budget;
        std::array<uint64_t, 2> weights;
        std::array<ExpertRoom, 2> experts;
    };
    split_wide_cuts_.assign((size_t) std::max(0, g.n_layers - 1), 0);
    std::vector<Boundary> ranges;
    for (int cut = 1; cut < g.n_layers; ++cut) {
        const std::array<ExpertRoom, 2> ex{expert_room(0, cut), expert_room(cut, g.n_layers)};
        const std::array<uint64_t, 2> weights{prefix[(size_t) cut] + fixed[0], prefix.back() - prefix[(size_t) cut] + fixed[1]};
        bool wide = !g.moe();
        if (g.moe() && homes >= g.n_expert && !cards.cards.empty()) {
            const auto device_of = [&](int c) {
                return cards.diag_same || (size_t) c >= cards.cards.size() ? cards.cards[0].device : cards.cards[(size_t) c].device;
            };
            const std::array<RangeBudget, 2> w{range_budget(0, cut, true, device_of(0)),
                                               range_budget(1, cut, true, device_of(1))};
            const uint64_t need0 = weights[0] + w[0].need() + expert_placed_bytes(ex[0], g.n_expert, g.n_used, homes, false);
            const uint64_t need1 = weights[1] + w[1].need() + expert_placed_bytes(ex[1], g.n_expert, g.n_used, homes, false);
            wide = cards.diag_same
                       ? need0 + need1 <= cards.cards[0].free
                       : cards.cards.size() >= 2 && need0 <= cards.cards[0].free && need1 <= cards.cards[1].free;
        }
        split_wide_cuts_[(size_t) cut - 1] = wide ? 1 : 0;
        const auto device_of = [&](int c) {
            return cards.diag_same || (size_t) c >= cards.cards.size() ? cards.cards[0].device : cards.cards[(size_t) c].device;
        };
        ranges.push_back({{range_budget(0, cut, wide, device_of(0)), range_budget(1, cut, wide, device_of(1))}, weights, ex});
    }

    const auto make_spec = [&](bool ram) {
        model::SplitSpec s;
        for (const auto& c : cards.cards) s.room.push_back(c.free);
        for (size_t i = 0; i < ranges.size(); ++i) {
            const Boundary& r = ranges[i];
            model::SplitSpec::Boundary b{};
            for (int c = 0; c < 2; ++c)
                b.need[c] = r.weights[c] + r.budget[c].need() +
                            expert_placed_bytes(r.experts[c], g.n_expert, g.n_used, homes, ram);
            if ((int) i + 1 > max_cut) b.refusal = "gemma4: the drafter's KV sources must be on the final card; lower the cut or use --spec 0";
            else if (cards.diag_same && b.need[0] + b.need[1] > cards.cards[0].free)
                b.refusal = "--diag-gpu-same: both parts need " + model::gib(b.need[0] + b.need[1]) + " on the main card";
            s.boundaries.push_back(std::move(b));
        }
        return s;
    };
    model::SplitSpec spec = make_spec(false);
    model::SplitCut cut = model::split_cut(cards, spec);
    if (!cut.error.empty() && g.moe() && automatic) {
        spec = make_spec(true);
        cut = model::split_cut(cards, spec);
        if (cut.error.empty()) basalt::log::info("basalt gemma4", "layer split: retry with RAM expert room");
    }
    if (!cut.error.empty() && kv_floor_ != 0 && cut.first.size() == 2 && cut.first[1] > 0 && cut.first[1] <= max_cut) {
        int64_t best = -1;
        std::string refusal;
        for (int at = automatic ? 1 : cut.first[1]; at <= (automatic ? max_cut : cut.first[1]); ++at) {
            const auto& r = ranges[(size_t) at - 1];
            const auto& b = spec.boundaries[(size_t) at - 1];
            std::vector<core::KvFloorCard> limits;
            int64_t fit = INT64_MAX;
            for (int c = 0; c < 2; ++c) {
                const auto& p = r.budget[c];
                const uint64_t own = b.need[c] - p.extra - p.floor.plan.conv(ctx_);
                const uint64_t room = cards.cards[c].free > own ? cards.cards[c].free - own : 0;
                limits.push_back({p.floor.label, p.floor.plan, room});
                fit = std::min(fit, p.floor.plan.fit(room));
            }
            if (fit > best) {
                best = fit;
                refusal = core::kv_floor_refusal(kv_floor_, limits);
            }
        }
        if (!refusal.empty())
            for (auto& b : spec.boundaries) if (b.refusal.empty()) b.refusal = refusal;
    }
    return spec;
}

bool Gemma4Model::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    if (cut.first.size() != 2 || devices.size() != 2 || cut.first[1] <= 0 || cut.first[1] >= pack_.geo.n_layers) {
        err = "gemma4: layer split needs two nonempty ranges";
        return false;
    }
    cut_ = cut.first[1];
    second_ = devices[1];
    tier_lo_ = {0, cut_};
    tier_n_ = {cut_, pack_.geo.n_layers - cut_};
    split_need_ = {cut.need[0], cut.need[1]};
    return true;
}

std::string Gemma4Model::split_part(size_t part) const {
    return model::gib(split_need_[part]) + (part == 0 ? ", head and logits" : (drafter_ ? ", drafter" : ""));
}

ExpertRoom Gemma4Model::expert_room(int lo, int hi) const {
    ExpertRoom r;
    for (int l = lo; l < hi && (size_t) l < pack_.experts.size(); ++l) {
        const uint64_t slot = (pack_.experts[(size_t) l].blob_bytes + 255) / 256 * 256;
        r.one_each += slot;
        r.slot = std::max(r.slot, slot);
    }
    return r;
}

core::ExpertTierSpec Gemma4Model::tier_spec(int part, const model::LoadRequest& req) const {
    const Geometry& g = pack_.geo;
    core::ExpertTierSpec s;
    s.area = "basalt gemma4";
    s.name = "gemma4";
    s.n_layers = tier_n_[(size_t) part];
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_embd;
    s.n_ff = g.n_ff_exp;
    for (int l = tier_lo_[(size_t) part]; l < tier_lo_[(size_t) part] + tier_n_[(size_t) part]; ++l) {
        const ExpertLayer& el = pack_.experts[(size_t) l];
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = el.gu_type;
        lay.d_type = el.d_type;
        lay.offset = el.offset;
        lay.blob_bytes = el.blob_bytes;
        lay.gelu = true;
        s.layers.push_back(lay);
    }
    s.path = pack_.experts_range.path;
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.gpus = req.gpus;
    if (split() && (size_t) part < req.gpus.cards.size()) {
        s.gpus.cards = {req.gpus.cards[(size_t) part]};
        s.gpus.cards.front().device = card_device(part);
        s.profile_layers = g.n_layers;
        s.profile_layer_lo = tier_lo(part);
        s.gpus.mode = program::GpuMode::One;
        s.gpus.given.clear();
    }
    s.diag_tier_ram = req.diag_tier_ram;
    s.diag_tier_vram = req.diag_tier_vram;
    s.diag_tier_frozen = req.diag_tier_frozen;
    // A split sizes each card's tier against its own free memory (open_tier's free_b already keeps the pool spare
    // aside), so the tier reserves nothing there; one card reserves the pool's spare as it always has.
    s.vram_reserve_mib = split() || req.diag_tier_frozen ? 0 : (int) ((pool_spare(part) + kMiB - 1) / kMiB);
    s.expert_cache = split() ? 0 : req.expert_cache;
    s.resident_budget = split() ? 0 : req.resident_budget;
    s.pool_workers = req.pool_workers;
    s.pool_affinity = req.pool_affinity;
    if (split()) {
        if (!split_pool_) split_pool_ = std::make_shared<kernels::cpu::ExpertPool>(
            kernels::cpu::start_pool_workers(req.pool_workers, req.pool_affinity_given, req.pool_affinity), req.pool_affinity);
        s.shared_pool = split_pool_;
    }
    s.pool_affinity_given = req.pool_affinity_given;
    s.expert_profile = req.expert_profile;
    // A split's per-card tier keeps its homes (the cut is sized against them and the staging is priced from them);
    // one card follows the request, lending segments when the tier is not frozen.
    const bool keep_homes = split() ? true : req.diag_tier_frozen;
    s.keep_homes = keep_homes;
    s.lend_segment = keep_homes ? 0 : (128ull << 20);
    return s;
}

bool Gemma4Model::open_tier(const model::LoadRequest& req, int part, uint64_t need, uint64_t free_b,
                            core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    const ExpertRoom room = expert_room(tier_lo(part), tier_lo(part) + tier_n(part));
    const uint64_t room_bytes = free_b > need ? free_b - need : 0;
    int64_t h = 0;
    for (int64_t candidate = g.n_expert; candidate >= 1; --candidate)
        if (expert_homes_fit(room, g.n_expert, (int) candidate, room_bytes)) { h = candidate; break; }
    const int layers = std::max(tier_n_[(size_t) part], 1);
    if (req.expert_cache > 0) h = std::min<int64_t>(h, req.expert_cache / layers);
    if (req.diag_tier_vram >= 0) h = std::min<int64_t>(h, req.diag_tier_vram);
    stage_slot_[(size_t) part] = room.slot;
    stage_experts_[(size_t) part] = (int) (g.n_expert - h);
    // The hand-off's host rows are sized for the widest window the tier's make() accepts (up to kBatchRows).
    tier_max_rows_ = gemma4::window_rows(std::max(req.sessions, 1), true);
    if (cudaHostAlloc((void**) &tier_rows_[(size_t) part], (size_t) kMoePairs * g.n_embd * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        tier_rows_[(size_t) part] = nullptr;
        err = "cannot pin the experts' host rows";
        return false;
    }
    core::OnDevice here(card_device(part));
    tier_[(size_t) part] = std::make_shared<core::ExpertTier>(tier_spec(part, req));
    core::ExpertTier::Reserve res;
    if (split() || req.diag_tier_frozen) {
        res.copies = need + expert_stage_reserve(room.slot, stage_experts_[(size_t) part]);
        res.homes = res.beside_homes = need;
    } else {
        const uint64_t attach_b = attach_bytes(pack_, n_ff_pad_, mlp_nvfp4_, ctx_, kv_, mxfp8_experts_, drafter_ != nullptr,
                                               std::max(req.sessions, 1));
        res.copies = attach_b + floor_bytes_ + kSessionOwn + kSessionGraphs;
        res.homes = need > pool_spare(part) ? need - pool_spare(part) : 0;
        res.modules = 128ull << 20;
        // When ExpertTier keeps card homes (not all experts fit in RAM), gemma4 does not lend or shrink ext slots
        // beside homes, so plan_ext() must leave res.homes intact for attach() and the KV pool. In copies-only mode
        // (main_card_homes == 0), reclaim() clamps to std::min(beside_homes, modules) = 128 MiB.
        res.beside_homes = res.homes > res.modules ? res.homes - res.modules : 0;
    }
    res.per_off = 2 * (uint64_t) room.slot;
    if (!tier_[(size_t) part]->open(res, tier_rows_[(size_t) part], reads, err)) return false;
    stage_experts_[(size_t) part] = (int) (g.n_expert - tier_[(size_t) part]->main_card_homes());
    return true;
}

}  // namespace basalt::models::gemma4
