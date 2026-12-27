// Startup and the dry run use the same KV layout, RAM reading and expert placement rules.
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace {

// The expert hand-off and kernel modules loaded by the first window.
constexpr uint64_t kModuleRoom = 256ull << 20;
// Device memory taken by the tier's transfer streams between open_base and plan_ext.
constexpr uint64_t kTierStreams = 2ull << 20;

uint64_t remaining(uint64_t bytes, uint64_t used) { return bytes > used ? bytes - used : 0; }

bool automatic_placement(const model::LoadRequest& req) {
    return req.expert_cache <= 0 && !req.resident_budget && !req.diag_tier_frozen && req.diag_tier_vram < 0 &&
           req.diag_tier_ram < 0;
}

// The optional verify proxy must leave room for the requested placement even with the larger homes reserve.
uint64_t verify_head(const Sizing& z, uint64_t bytes, uint64_t free, int64_t exact) {
    const auto& t = z.tier;
    const uint64_t unit = z.slot * t.blob.size();
    uint64_t room = z.need + (uint64_t) t.top_k * unit;
    if (exact > 0) room = std::max(room, t.homes + (t.n_expert - exact) * t.per_off + exact * unit);
    return free >= room + t.vram_floor + bytes ? bytes : 0;
}

// Device pages and the pinned ranges use different allocation units. The indexer is interleaved, but every
// attention layer has a separate host range and the drafter stores BF16 rows regardless of the requested KV.
struct Layout {
    int64_t context;
    uint64_t state, fixed, first_need, one_each, host_room, proxy;
    bool all_states;
    core::KvFloorPlan host;
};

void place_host(Sizing& z, const StartMemory& mem, const Layout& layout, int64_t floor) {
    auto& t = z.tier;
    if (mem.host_gran) {
        z.host_held = layout.host.bytes(floor);
        z.kv_host_bytes = std::max(z.host_held, layout.host.conv(layout.context));
    }
    t.host_available = remaining(mem.host.shared_room(true), z.kv_host_bytes);
    t.host_physical = remaining(mem.host.physical().shared_room(true), z.kv_host_bytes);
    t.cgroup_available = mem.host.cgroup_available;
    t.cgroup_limit = mem.host.cgroup_limit;
    if (t.cgroup_available != UINT64_MAX) t.cgroup_available = remaining(t.cgroup_available, z.kv_host_bytes);
    t.host_buffers = mem.pinned + z.kv_host_bytes;
    // ExpertTier::open reserves the device page tables for the RAM tier after the physical floor was held.
    if (mem.known && t.diag_tier_ram != 0) {
        const uint64_t extra = core::plan_reserve(t.ram_reserve) - t.ram_reserve;
        const uint64_t room = core::ram_tier_room(mem.host, t.ram_reserve, true, extra + z.host_held);
        z.pin_map = core::pin_map_reserve_bytes(room, t.resident_budget, layout.one_each * t.n_expert);
    }
}

bool place_floor(Sizing& z, const Layout& layout, const StartMemory& mem, uint64_t free_b, int64_t floor) {
    auto& t = z.tier;
    place_host(z, mem, layout, floor);
    const uint64_t held = z.floor.plan.bytes(floor);
    const uint64_t covered = core::kv_floor_size(floor, z.slots, layout.context, [](int64_t) { return uint64_t{1}; });
    const uint64_t extra = covered ? covered - 1 : 0;
    // Every additional covered slot needs a graph, but its fixed pages replace any state reserved already.
    z.need = layout.first_need + extra * kSlotGraphs - (layout.all_states ? extra * layout.state : 0);
    const uint64_t unheld = (uint64_t) z.slots - 1 - extra;
    const uint64_t budgeted = std::max(z.one_conv, held) + (1 + extra) * kSlotGraphs +
                              (layout.all_states ? unheld * (layout.fixed + kSlotGraphs) : 0);
    t.kv_growth = z.pool - budgeted + z.lendable;
    t.kv_floor = held;
    t.kv_floor_one_conv = z.one_conv;
    const uint64_t credit = std::min(held, z.one_conv);
    const uint64_t available = remaining(free_b, held - credit + z.pin_map);
    const auto r = tier_reserve(z);
    t.copies = r.copies;
    t.homes = r.homes;
    t.per_off = r.per_off;
    t.beside_homes = r.beside_homes;
    t.modules = r.modules;
    t.caches = r.caches;
    z.vhead = verify_head(z, layout.proxy, available, t.exact);
    t.free = remaining(free_b, held + z.pin_map + z.vhead);
    if (z.kv_host_bytes > layout.host_room) return false;
    if (!floor) return true;
    if (available < z.need + t.vram_floor) return false;
    const auto fit = model::plan_tier(t);
    if (!fit.satisfies(t)) return false;
    // Only the base receives credit for held pages. The extension can use idle prompt space on one card.
    const int64_t minimum = fit.main ? 1 : t.top_k;
    const int64_t base = std::max(minimum, std::min(t.exact, fit.base));
    const uint64_t beside = fit.main ? t.homes + (t.n_expert - base) * t.per_off : t.copies;
    uint64_t after = beside - credit + base * layout.one_each;
    if (t.exact > fit.base) {
        // plan_ext reads free VRAM after the homes and streams are live. The two open_sized arenas
        // each have their own read-past guard and round separately (cudaMalloc homes, VMM copies).
        const uint64_t homes = core::cuda_malloc_bytes(base * layout.one_each + core::ExpertCache::kReadPast);
        const uint64_t copies = core::kv_pages((t.exact - base) * layout.one_each + core::ExpertCache::kReadPast, mem.gran);
        after = std::max(after, t.beside_homes + t.modules + homes + kTierStreams + copies);
    }
    z.floor.after = after + t.vram_floor + z.pin_map + z.vhead;
    return held <= remaining(free_b, z.floor.after);
}

std::string refusal(const Sizing& z, const Layout& layout, const model::LoadRequest& req, const StartMemory& mem,
                    uint64_t free_b) {
    const auto mib = [](uint64_t b) { return std::to_string(b >> 20) + " MiB"; };
    if (mem.host_gran && layout.host.conv(layout.context) > layout.host_room)
        return "--kv-resident host: one conversation at --max-context " + std::to_string(layout.context) + " needs " +
               mib(layout.host.conv(layout.context)) + " of pinned RAM, " + mib(layout.host_room) + " available; lower --max-context";

    // At fixed context more tokens fill the current slot, then start another. Recompute placement for the
    // candidate, not the requested number of slots: the state credit, graphs and optional head can all change.
    Sizing candidate = z;
    int64_t lo = 0, hi = (int64_t) z.slots * layout.context;
    if (req.kv_floor > 0) hi = std::min(hi, req.kv_floor);
    while (hi - lo > 1) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (place_floor(candidate, layout, mem, free_b, mid)) lo = mid;
        else hi = mid;
    }
    const bool host = z.kv_host_bytes > layout.host_room;
    std::string why = "--kv-pool " + core::kv_floor_asked(req.kv_floor, z.slots, layout.context) + " needs ";
    if (host) why += mib(z.kv_host_bytes) + " of pinned RAM, " + mib(layout.host_room) + " available";
    else why += mib(z.tier.kv_floor) + " of KV, " + mib(z.floor.plan.bytes(lo)) + " available";
    if (req.expert_cache > 0) why += " with --expert-cache " + std::to_string(req.expert_cache);
    if (lo) return why + "; limit is --kv-pool " + std::to_string(lo);
    place_floor(candidate, layout, mem, free_b, 0);
    if (!model::plan_tier(candidate.tier).satisfies(candidate.tier))
        return why + "; the expert placement does not fit even without a floor";
    return why + "; no floor fits, use --kv-pool on";
}

}  // namespace

void StartMemory::charge(uint64_t bytes) {
    pinned += bytes;
    host.available = remaining(host.available, bytes);
    host.pinnable = remaining(host.pinnable, bytes);
    host.host_available = remaining(host.host_available, bytes);
    host.host_pinnable = remaining(host.host_pinnable, bytes);
    host.physical_available = remaining(host.physical_available, bytes);
    if (host.commit_available != UINT64_MAX) host.commit_available = remaining(host.commit_available, bytes);
    if (host.cgroup_available != UINT64_MAX) host.cgroup_available = remaining(host.cgroup_available, bytes);
    if (host.ancestor_available != UINT64_MAX) host.ancestor_available = remaining(host.ancestor_available, bytes);
    if (pin_limit != UINT64_MAX) pin_limit = remaining(pin_limit, bytes);
}

StartMemory start_memory(const model::LoadRequest& req, const model::MemoryAsk* ask) {
    StartMemory mem;
    device_limits(req, mem);
    mem.known = platform::host_available_memory(mem.host);
    if (!mem.known && ask && (ask->host_pinnable || ask->host_available)) {
        mem.host.available = mem.host.host_available = ask->host_available;
        mem.host.pinnable = mem.host.host_pinnable = ask->host_pinnable.value_or(ask->host_available);
        mem.known = true;
    } else if (!mem.known && mem.host_gran) {
        mem.pin_limit = std::min(mem.pin_limit, platform::ram_budget());
    }
    mem.total = mem.host.capacity(platform::total_physical_memory()).shared_room(true);
    return mem;
}

bool automatic_copies(const model::LoadRequest& req) {
    return req.gpus.mode == program::GpuMode::One && automatic_placement(req);
}

int verify_window_rows(const model::LoadRequest& req, int drafts) {
    if (req.sessions <= 1 && drafts == kMaxDrafts &&
        (req.gpus.mode == program::GpuMode::One || req.gpus.mode == program::GpuMode::Tensor ||
         req.gpus.mode == program::GpuMode::Peer))
        return kSoloRows;
    return kRows;
}

Sizing size_start(const Geometry& g, KvFmt kv, bool mtp, int drafts, int64_t context, const model::LoadRequest& req,
                  const std::vector<ExpertLayer>& layers, uint64_t free_b, int reserve_mib, const StartMemory& mem) {
    Sizing z;
    z.slots = std::max(1, req.sessions);
    z.batch_rows = z.slots > 1 ? std::max(kRows, model::batch_window_rows(z.slots, drafts + 1, kBatchCap)) : 0;
    z.verify_rows = verify_window_rows(req, drafts);
    auto& t = z.tier;
    t.ram_reserve = platform::ram_reserve();
    t.vram_floor = (uint64_t) reserve_mib << 20;
    if (mem.unified) {
        const uint64_t reserve = mem.known ? platform::effective_ram_reserve(mem.host, t.ram_reserve) : t.ram_reserve;
        t.vram_floor = std::max(t.vram_floor, reserve);
    }
    if (req.kv_floor && !mem.gran) {
        z.why = "--kv-pool " + core::kv_floor_text(req.kv_floor) + " needs the driver's virtual memory management";
        return z;
    }
    Layout layout{};
    layout.context = context;
    layout.host_room = mem.pin_limit;
    if (mem.host_gran) {
        const int n = g.sdsa_layers();
        z.kv_per_token = (uint64_t) (n + (mtp ? 1 : 0)) * ((kIdxRowBytes + 15ull) & ~15ull);
        layout.host.slots = z.slots;
        layout.host.context = context;
        layout.host.conv = [n, kv, mtp, gran = mem.host_gran](int64_t positions) {
            return (uint64_t) n * core::kv_pages(kv_row_bytes(kv) * (uint64_t) positions, gran) +
                   (mtp ? core::kv_pages(kv_row_bytes(KvFmt::Bf16) * (uint64_t) positions, gran) : 0);
        };
        if (mem.known) layout.host_room = std::min(layout.host_room, platform::ram_usable(mem.host, t.ram_reserve));
    } else {
        z.kv_per_token = cell_bytes(g, kv, mtp);
    }
    layout.state = slot_bytes(g, mtp, z.verify_rows);
    layout.fixed = core::kv_pages(layout.state - kSlotGraphs, mem.gran);
    z.cells = z.kv_per_token * (uint64_t) context;
    z.one_conv = core::kv_pages(z.cells, mem.gran) + layout.fixed;
    z.pool = (uint64_t) z.slots * (z.one_conv + kSlotGraphs);
    if (req.kv_floor) {
        auto& plan = z.floor.plan;
        plan.slots = z.slots;
        plan.context = context;
        plan.conv = [row = z.kv_per_token, fixed = layout.fixed, gran = mem.gran](int64_t n) {
            return n > 0 ? core::kv_pages(row * (uint64_t) n, gran) + fixed : 0;
        };
    } else if (context > kDefaultContext && z.slots == 1 && mem.gran && automatic_placement(req) &&
               (req.gpus.mode == program::GpuMode::One || req.gpus.mode == program::GpuMode::Peer)) {
        z.lendable = z.kv_per_token * (uint64_t) (context - kDefaultContext);
    }
    layout.all_states = mem.host_gran || req.diag_tier_frozen;
    const uint64_t states = core::policy::slot_state_room(layout.state, z.slots, layout.all_states);
    const uint64_t slack = (uint64_t) z.slots * (mem.host_gran ? 8ull : 4ull) * (1ull << 20);
    layout.first_need = z.cells + slack + states + batch_bytes(g, z.batch_rows, z.verify_rows, context) + kModuleRoom;
    t.n_expert = g.n_expert;
    t.top_k = g.n_used;
    t.keep_homes = req.mmap_experts || (mem.unified && req.diag_tier_ram < 0);
    t.diag_tier_ram = req.mmap_experts ? 0 : req.diag_tier_ram;
    t.resident_budget = req.resident_budget;
    t.host_total = mem.total;
    if (req.expert_cache > 0) {
        t.cap = req.expert_cache / (int64_t) layers.size();
        t.exact = std::min<int64_t>(t.cap, t.n_expert);
    }
    if (req.diag_tier_vram >= 0) t.cap = t.cap < 0 ? req.diag_tier_vram : std::min<int64_t>(t.cap, req.diag_tier_vram);
    t.blob.reserve(layers.size());
    for (const ExpertLayer& el : layers) {
        const uint64_t aligned = (el.blob_bytes + 255) / 256 * 256;
        z.slot = std::max(z.slot, aligned);
        layout.one_each += aligned;
        t.blob.push_back(el.blob_bytes);
    }
    if (req.vision || z.slots > 1 || req.gpus.cards.size() > 1 ||
        core::policy::staging_possible(free_b, layout.one_each, 2 * z.slot, g.n_expert))
        z.prompt_room = PromptPath::reserve_bytes(g, context);
    z.fill_prompt_room = req.gpus.cards.size() <= 1;
    if (kernels::mx_vhead_supported(g.n_embd, g.n_vocab, 1))
        layout.proxy = kernels::mx_vproxy_bytes(g.n_embd, g.n_vocab) + kernels::mx_vhead_scratch_bytes();
    if (!place_floor(z, layout, mem, free_b, req.kv_floor)) z.why = refusal(z, layout, req, mem, free_b);
    return z;
}

core::ExpertTier::Reserve tier_reserve(const Sizing& sizing) {
    core::ExpertTier::Reserve res;
    res.copies = sizing.need - sizing.lendable;
    res.caches = sizing.one_conv - sizing.lendable;
    res.homes = sizing.need + sizing.prompt_room;
    res.per_off = sizing.prompt_room ? 2 * sizing.slot : 0;
    // On one card, elastic copies can occupy idle prompt space. Peer prompts close them all before staging.
    const uint64_t room = sizing.fill_prompt_room ? res.copies : res.homes;
    res.beside_homes = room > kModuleRoom ? room - kModuleRoom : 0;
    res.modules = kModuleRoom;
    return res;
}

}  // namespace basalt::models::mistral5
