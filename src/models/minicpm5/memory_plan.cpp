#include "memory_plan.hpp"
#include "../../program/serve/state.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>

namespace basalt::models::minicpm5 {

int64_t Sizing::history_width(int64_t ctx) {
    // Each row is padded to the requested penalty window even for a short context.
    return std::max<int64_t>(program::serve::Runtime::kPenaltyWindowCap, ctx);
}

size_t Sizing::partial_floats(int64_t ctx) const {
    // Split-K, attention and routed outputs use the same storage at different points on one stream.
    return std::max({split_floats, size_t(MaxPairs) * H, kernels::gqa_decode_scratch_floats(ctx, AttentionRows, Heads, D)});
}

void Sizing::size_card(model::CardMemory& c, int64_t ctx, bool int8) const {
    using core::cuda_malloc_bytes;
    c.weights = weights;
    c.workspace = scratch + cuda_malloc_bytes(history_count(ctx) * sizeof(int32_t)) +
                  cuda_malloc_bytes(partial_floats(ctx) * sizeof(float));
    c.kv_per_token = 2 * layers * (cache_data_bytes(1, int8) + cache_scale_bytes(1, int8));
    c.kv = c.kv_full = 2 * layers * (cuda_malloc_bytes(cache_data_bytes(ctx, int8)) +
                                    cuda_malloc_bytes(cache_scale_bytes(ctx, int8)));
    c.runtime = core::pin_mapping_bytes(pinned);
}

std::string StartPlan::refusal(int64_t ctx, bool int8, uint64_t free) const {
    const auto fits = [&](int64_t n) {
        model::CardMemory card;
        size.size_card(card, n, int8);
        return card.used() + minimum + (unified ? size.pinned : 0) <= free;
    };
    if (ctx > 0 && ctx <= MaxContext && fits(ctx)) return {};
    const auto limit = model::largest_context(1, MaxContext, 1, fits);
    return "minicpm5: --max-context " + std::to_string(ctx) +
           (limit ? " does not fit, maximum " + std::to_string(limit)
                  : " cannot fit even one token with the weights and minimum expert tier");
}

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) try {
    if (ask.cards.size() != 1 || !ask.file) {
        p.reason = "minicpm5: expected one card and one native pack";
        return;
    }
    const auto& plan = ask.reads->get<StartPlan>([&](StartPlan& out) {
        const core::OnDevice on(ask.cards.front().device);
        out = Model::measure(ask.req, *ask.file);
    });
    const auto& spec = plan.spec;
    const auto& room = ask.cards.front();
    p.kv = ask.kv.empty() ? model::kv_default(cache_formats()) : ask.kv;
    if (!model::kv_accepts(cache_formats(), p.kv)) {
        p.reason = model::kv_refusal(cache_formats(), p.kv);
        return;
    }
    p.context = ask.context;
    p.longest = MaxContext;
    p.experts_total = spec.n_layers * Experts;
    p.experts_total_bytes = spec.range.bytes;
    p.host.pinned = plan.size.pinned;
    p.host.available = ask.host_available;
    model::CardMemory c;
    c.device = room.device;
    c.role = "main";
    c.free = room.free;
    c.total = room.total;
    c.reserve = uint64_t(spec.vram_reserve_mib) << 20;
    platform::HostMemory hm;
    const bool have_host = platform::host_available_memory(hm);
    const uint64_t reserve = platform::ram_reserve();
    if (plan.unified) c.reserve = std::max(c.reserve, have_host ? platform::effective_ram_reserve(hm, reserve) : reserve);
    const bool int8 = p.kv == "int8";
    plan.size.size_card(c, std::clamp<int64_t>(p.context, 1, MaxContext), int8);
    if (plan.unified) c.runtime += p.host.pinned;
    p.why = plan.refusal(p.context, int8, c.free);

    model::TierAsk t;
    for (const auto& layer : spec.layers) t.blob.push_back(layer.blob_bytes);
    t.n_expert = spec.n_expert;
    t.top_k = spec.top_k;
    t.copies = plan.reserve.copies;
    t.unified = plan.unified;
    t.keep_homes = spec.keep_homes;
    t.resident_budget = spec.resident_budget;
    t.diag_tier_ram = spec.diag_tier_ram;
    t.homes = plan.reserve.homes;
    t.modules = plan.reserve.modules;
    t.vram_floor = c.reserve;
    if (spec.expert_cache > 0) t.cap = spec.expert_cache / spec.n_layers;
    if (spec.diag_tier_vram >= 0 && (t.cap < 0 || spec.diag_tier_vram < t.cap)) t.cap = spec.diag_tier_vram;
    const uint64_t available = have_host ? hm.shared_room(true) : ask.host_available;
    t.host_total = hm.capacity(platform::total_physical_memory()).shared_room(true);
    t.cgroup_limit = hm.cgroup_limit;
    // On a shared pool the card runtime already includes the pinned allocation.
    t.host_buffers = (plan.unified ? 0 : p.host.pinned) + core::pin_tracking_bytes(p.host.pinned);
    t.host_available = available > t.host_buffers ? available - t.host_buffers : 0;
    if (have_host) {
        const auto physical = hm.physical().shared_room(true);
        t.host_physical = physical - std::min(physical, t.host_buffers);
    }
    if (hm.cgroup_available != ~uint64_t{0})
        t.cgroup_available = hm.cgroup_available - std::min(hm.cgroup_available, t.host_buffers);
    t.ram_reserve = reserve;
    model::plan_tier_card(c, t, spec.n_layers, "minicpm5: insufficient space for the expert tier", p);
} catch (const std::exception& e) {
    p.reason = std::string("minicpm5: ") + e.what();
}

}  // namespace basalt::models::minicpm5
