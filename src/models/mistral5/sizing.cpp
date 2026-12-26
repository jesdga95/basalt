// The dry run and startup use the same KV layout, verification window and expert placement reserves.
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"

#include "basalt/core/kv_floor.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace {

// The expert hand-off and kernel modules loaded by the first window.
constexpr uint64_t kModuleRoom = 256ull << 20;

// Session::init maps one host range per layer, not one interleaved range. Only the indexer is on the card.
uint64_t host_pages(const Geometry& g, KvFmt kv, bool mtp, int slots, int64_t context, int64_t floor, uint64_t gran) {
    const int layers = g.sdsa_layers();
    const auto conv = [=](int64_t n) {
        return (uint64_t) layers * core::kv_pages(kv_row_bytes(kv) * (uint64_t) n, gran) +
               (mtp ? core::kv_pages(kv_row_bytes(KvFmt::Bf16) * (uint64_t) n, gran) : 0);
    };
    return core::kv_floor_size(floor == core::kKvFloorFull ? floor : std::max(floor, context), slots, context, conv);
}

// A refusal's limit pays for the graphs of the slots that fit, not all the slots that were asked for.
// A frozen tier (and host KV) already budgets each slot's state, so only the difference is new there.
uint64_t floor_room(uint64_t free_b, uint64_t first, uint64_t one_conv, uint64_t reserved_state) {
    if (free_b < first) return 0;
    const uint64_t additional = one_conv + kSlotGraphs - reserved_state;
    const uint64_t left = free_b - first;
    const uint64_t partial = left % additional + reserved_state;
    return (1 + left / additional) * one_conv + (partial > kSlotGraphs ? partial - kSlotGraphs : 0);
}

bool automatic_placement(const model::LoadRequest& req) {
    return req.expert_cache <= 0 && !req.resident_budget && !req.diag_tier_frozen && req.diag_tier_vram < 0 &&
           req.diag_tier_ram < 0;
}

}  // namespace

bool automatic_copies(const model::LoadRequest& req) {
    return req.gpus.mode == program::GpuMode::One && automatic_placement(req);
}

int verify_window_rows(const model::LoadRequest& req, int drafts) {
    // A single slot drafting kMaxDrafts verifies kSoloRows rows on one card, on a tensor pair and beside a peer alike.
    if (req.sessions <= 1 && drafts == kMaxDrafts &&
        (req.gpus.mode == program::GpuMode::One || req.gpus.mode == program::GpuMode::Tensor ||
         req.gpus.mode == program::GpuMode::Peer))
        return kSoloRows;
    return kRows;
}

Sizing size_start(const Geometry& g, KvFmt kv, bool mtp, int drafts, int64_t context, const model::LoadRequest& req,
                  const std::vector<ExpertLayer>& layers, uint64_t free_b, int reserve_mib) {
    Sizing z;
    z.slots = std::max(1, req.sessions);
    z.batch_rows = z.slots > 1 ? std::max(kRows, model::batch_window_rows(z.slots, drafts + 1, kBatchCap)) : 0;
    z.verify_rows = verify_window_rows(req, drafts);
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (req.kv_floor && !gran) {
        z.why = "--kv-pool " + core::kv_floor_text(req.kv_floor) + " needs the driver's virtual memory management";
        return z;
    }
    z.host_gran = req.kv_host_vmm ? core::vmm::host_granularity() : 0;
    if (z.host_gran) {
        z.kv_per_token = (uint64_t) (g.sdsa_layers() + (mtp ? 1 : 0)) * ((kIdxRowBytes + 15ull) & ~15ull);
        z.kv_host_bytes = host_pages(g, kv, mtp, z.slots, context, req.kv_floor, z.host_gran);
        platform::HostMemory hm;
        if (req.kv_floor && platform::host_available_memory(hm)) {
            const uint64_t room = platform::ram_usable(hm, platform::ram_reserve());
            if (z.kv_host_bytes > room) {
                z.why = "--kv-pool " + core::kv_floor_text(req.kv_floor) + " with --kv-resident host needs " +
                        std::to_string(z.kv_host_bytes >> 20) + " MiB of pinned RAM, " + std::to_string(room >> 20) + " MiB available";
                return z;
            }
        }
    } else {
        z.kv_per_token = cell_bytes(g, kv, mtp);
    }

    // The two device ranges map separately. The graphs count against the pool but cannot use reservoir pages.
    const uint64_t state = slot_bytes(g, mtp, z.verify_rows);
    const uint64_t fixed = core::kv_pages(state - kSlotGraphs, gran);
    z.cells = z.kv_per_token * (uint64_t) context;
    z.one_conv = core::kv_pages(z.cells, gran) + fixed;
    z.pool = (uint64_t) z.slots * (z.one_conv + kSlotGraphs);
    if (req.kv_floor) {
        auto& plan = z.floor.plan;
        plan.slots = z.slots;
        plan.context = context;
        plan.conv = [row = z.kv_per_token, fixed, gran](int64_t n) {
            return n > 0 ? core::kv_pages(row * (uint64_t) n, gran) + fixed : 0;
        };
    } else if (context > kDefaultContext && z.slots == 1 && automatic_placement(req) &&
               (req.gpus.mode == program::GpuMode::One || (req.gpus.mode == program::GpuMode::Peer && peer_lazy_kv(req)))) {
        // Only automatic copies borrow the unbacked tail. Peer homes retain the full reserve.
        z.lendable = z.kv_per_token * (uint64_t) (context - kDefaultContext);
    }

    // Reserve one context, not the cap. Frozen tiers and host KV leave room for every slot's state. A floor
    // already supplies the fixed pages of its additional slots, but each still needs its graphs outside the pool.
    const uint64_t covered = core::kv_floor_size(req.kv_floor, z.slots, context, [](int64_t) { return uint64_t{1}; });
    const uint64_t extra_slots = covered > 0 ? covered - 1 : 0;
    const bool all_states = z.host_gran || req.diag_tier_frozen;
    const uint64_t states = core::policy::slot_state_room(state, z.slots, all_states);
    const uint64_t slack = (uint64_t) z.slots * (z.host_gran ? 8ull : 4ull) * (1ull << 20);
    const uint64_t first_need = z.cells + slack + states + batch_bytes(g, z.batch_rows, z.verify_rows, context) + kModuleRoom;
    const uint64_t reserved_state = all_states ? state : 0;
    z.need = first_need + extra_slots * kSlotGraphs - extra_slots * reserved_state;

    uint64_t one_each = 0;
    for (const ExpertLayer& el : layers) {
        const uint64_t aligned = (el.blob_bytes + 255) / 256 * 256;
        z.slot = std::max(z.slot, aligned);
        one_each += aligned;
    }
    const uint64_t held = z.floor.plan.bytes(req.kv_floor);
    const uint64_t extra = held - std::min(held, z.one_conv);
    const uint64_t available = free_b - std::min(free_b, extra);
    if (req.vision || z.slots > 1 || req.gpus.cards.size() > 1 ||
        core::policy::staging_possible(available, one_each, 2 * z.slot, g.n_expert))
        z.prompt_room = PromptPath::reserve_bytes(g, context);
    z.fill_prompt_room = req.gpus.cards.size() <= 1;
    z.vhead = vhead_bytes(g, layers, z, req.expert_cache, available, (uint64_t) reserve_mib << 20);
    if (req.kv_floor) {
        core::ExpertTierSpec spec;
        spec.vram_reserve_mib = reserve_mib;
        spec.top_k = g.n_used;
        spec.layers.resize(layers.size());
        for (size_t i = 0; i < layers.size(); ++i) spec.layers[i].blob_bytes = layers[i].blob_bytes;
        // The tier credits the held pages up to one whole conversation. Keep the head, scratch and modules separate.
        auto r = tier_reserve(z);
        r.copies = first_need;
        const uint64_t first = z.vhead + core::ExpertTier::least_free(spec, r);
        z.floor.after = first + extra_slots * kSlotGraphs - extra_slots * reserved_state - z.one_conv;
        if (first > free_b || held > free_b - std::min(free_b, z.floor.after)) {
            const uint64_t room = floor_room(free_b, first, z.one_conv, reserved_state);
            z.why = core::kv_floor_refusal(req.kv_floor, {{"", z.floor.plan, room}});
        }
    }
    return z;
}

core::ExpertTier::Reserve tier_reserve(const Sizing& sizing) {
    core::ExpertTier::Reserve res;
    res.copies = sizing.need - sizing.lendable;
    res.caches = sizing.one_conv - sizing.lendable;
    // Prompt buffers for at least an 8K-row chunk and staging for a layer's two-ahead copies of off-card experts.
    res.homes = sizing.need + sizing.prompt_room;
    res.per_off = sizing.prompt_room ? 2 * sizing.slot : 0;
    // On one card, elastic copies can occupy idle prompt space. Peer prompts close them all before staging.
    const uint64_t room = sizing.fill_prompt_room ? res.copies : res.homes;
    res.beside_homes = room > kModuleRoom ? room - kModuleRoom : 0;
    res.modules = kModuleRoom;
    return res;
}

}  // namespace basalt::models::mistral5
