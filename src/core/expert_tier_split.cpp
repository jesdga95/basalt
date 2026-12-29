// src/core/expert_tier_split.cpp - coordinated RAM-tier and resident-budget sizing across layer-split stages.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace basalt::core {

ExpertTier::OpenProbe::OpenProbe(OpenProbe&& o) noexcept
    : reserve(o.reserve), device(o.device), one_each(o.one_each), one_each_ram(o.one_each_ram), max_blob(o.max_blob),
      compact_ram_total(o.compact_ram_total), free_b(o.free_b), ram_reserve(o.ram_reserve),
      eff_ram_reserve(o.eff_ram_reserve), vram_floor(o.vram_floor),
      unified_gpu_reserve(o.unified_gpu_reserve), planned_vram_bytes(o.planned_vram_bytes),
      avail_ram_room(o.avail_ram_room), swap_ram_room(o.swap_ram_room), unified(o.unified),
      any_per_expert(o.any_per_expert), copies(o.copies), main_homes(o.main_homes),
      uniform_peer_slots(o.uniform_peer_slots), peer_slots(o.peer_slots), early_vram_guard(o.early_vram_guard),
      ranked_bytes(std::move(o.ranked_bytes)) {
    o.early_vram_guard = nullptr;
}

ExpertTier::OpenProbe::~OpenProbe() {
    if (early_vram_guard) {
        const core::OnDevice on(device);
        cudaFree(early_vram_guard);
        early_vram_guard = nullptr;
    }
}

uint64_t ExpertTier::homes_room(const OpenProbe& p, int homes) const {
    return p.reserve.homes + (uint64_t) std::max(n_expert_ - homes, 0) * p.reserve.per_off;
}

uint64_t ExpertTier::main_homes_bytes(const OpenProbe& p, int homes) const {
    if (homes <= 0) return 0;
    return p.any_per_expert ? tiered_base_bytes(homes, /*allow_weighted=*/false) : (uint64_t) homes * p.one_each;
}

uint64_t ExpertTier::homes_commit(const OpenProbe& p, int homes) const {
    return main_homes_bytes(p, homes) + homes_room(p, homes) - p.reserve.homes;
}

uint64_t ExpertTier::floor_credit(const OpenProbe& p, uint64_t beside) const {
    return core::policy::kv_floor_credit(s_.kv_floor_bytes, s_.kv_floor_one_conv, p.reserve.caches, beside,
                                         p.reserve.modules);
}

int ExpertTier::copies_in(const OpenProbe& p, uint64_t room) const {
    int n = (int) core::policy::slots_beside(room, p.reserve.copies + p.vram_floor, p.one_each, n_expert_);
    if (p.any_per_expert)
        n = (int) std::max<int64_t>(n, fit_tiered_slots(room, p.reserve.copies, p.vram_floor, n_expert_));
    return n;
}

int ExpertTier::main_homes_in(const OpenProbe& p, uint64_t room) const {
    int n = (int) core::policy::homes_beside(room, p.reserve.homes + p.vram_floor, p.one_each, p.reserve.per_off,
                                             n_expert_);
    if (p.any_per_expert)
        n = (int) std::max<int64_t>(
            n, fit_tiered_slots(room, homes_room(p, 0), p.vram_floor, n_expert_, /*allow_weighted=*/false));
    return n;
}

uint64_t ExpertTier::cold_ram_bytes(int homed) const {
    uint64_t sum = 0;
    for (int l = 0; l < n_layers_; ++l) {
        if (has_per_expert(l)) {
            for (int r = homed; r < n_expert_; ++r) sum += blob_bytes_at(l, ranked(l, r));
        } else {
            // A uniform layer keeps a free place when experts move between RAM and device homes.
            const int cold = std::max(0, n_expert_ - homed);
            sum += (uint64_t) (cold + (cold > 0 && homed > 0)) * s_.layers[(size_t) l].blob_bytes;
        }
    }
    return sum;
}

bool ExpertTier::open_split(const std::vector<SplitStage>& stages, core::LoadPlan& reads, std::string& err) {
    if (stages.empty()) return true;
    for (const SplitStage& st : stages) {
        if (!st.tier) {
            err = "expert tier: null split stage";
            return false;
        }
    }
    if (stages.size() == 1) {
        const core::OnDevice on(stages[0].device);
        return stages[0].tier->open(stages[0].reserve, stages[0].h_rows, reads, err);
    }

    const size_t ns = stages.size();
    std::vector<OpenProbe> probes(ns);
    std::map<int, uint64_t> planned_vram;
    for (size_t c = 0; c < ns; ++c) {
        const core::OnDevice on(stages[c].device);
        if (!stages[c].tier->probe_open(stages[c].reserve, stages[c].h_rows, planned_vram[stages[c].device],
                                        probes[c], err))
            return false;
        planned_vram[stages[c].device] += probes[c].planned_vram_bytes;
    }
    // lab: LAB_NO_HOMES=1: no expert has a fixed place on the card. All its slots are copies that follow use, they take the room
    // a home leaves for long prompts, and a prompt borrows only as many as its workspaces need (lend)
    std::vector<int> card_places(ns, 0);   // lab: LAB_RAM_EVEN: what each card holds a layer
    for (size_t c = 0; c < ns; ++c) card_places[c] = probes[c].main_homes;
    if (std::getenv("LAB_NO_HOMES") != nullptr)
        for (size_t c = 0; c < ns; ++c) probes[c].main_homes = 0;

    // One machine-wide host memory probe before any stage commits RAM in load_ram().
    platform::HostMemory hm;
    const uint64_t ram_reserve = platform::ram_reserve();
    const uint64_t plan_extra = core::plan_reserve(ram_reserve) - ram_reserve;
    uint64_t free_raw = 0, avail = 0;
    uint64_t usable_phys = 0;   // the same usable RAM without the commit bound (the OS file cache takes no commit charge)
    auto read_usable = [&] {
        const bool ok = platform::host_available_memory(hm);
        free_raw = ok ? hm.pinnable : 0;
        avail = free_raw > reads.planned_ram_bytes ? free_raw - reads.planned_ram_bytes : 0;
        const uint64_t usable_now = ok ? platform::ram_usable(hm, ram_reserve, true) : 0;
        const uint64_t phys_now = ok ? platform::ram_usable(hm.physical(), ram_reserve, true) : 0;
        usable_phys = phys_now > reads.planned_ram_bytes ? phys_now - reads.planned_ram_bytes : 0;
        return usable_now > reads.planned_ram_bytes ? usable_now - reads.planned_ram_bytes : 0;
    };
    uint64_t tier_extra = 0;   // process-local file-cache keep once experts stay in the file
    uint64_t usable = read_usable();

    uint64_t total_host_bytes = 0;
    int total_moe_layers = 0;
    uint64_t shared_budget = 0;
    bool any_diag_ram = false;
    bool any_unified = false;
    for (size_t c = 0; c < ns; ++c) {
        const ExpertTier* t = stages[c].tier;
        total_host_bytes += t->host_bytes_;
        total_moe_layers += t->n_layers_;
        if (t->s_.resident_budget > 0)
            shared_budget = shared_budget == 0 ? t->s_.resident_budget : std::min(shared_budget, t->s_.resident_budget);
        any_diag_ram = any_diag_ram || t->s_.diag_tier_ram >= 0;
        any_unified = any_unified || probes[c].unified;
    }
    const bool ram_given = shared_budget > 0 || any_diag_ram;

    const uint64_t whole_room = core::ram_tier_room(hm.capacity(platform::total_physical_memory()), ram_reserve, true,
                                                    total_host_bytes + plan_extra);

    std::vector<int> ram_cap(ns, 0);
    for (size_t c = 0; c < ns; ++c) {
        const ExpertTier* t = stages[c].tier;
        const OpenProbe& p = probes[c];
        const uint64_t slice_room = core::policy::split_ram_share(whole_room, t->n_layers_, total_moe_layers);
        const int eff_main = std::min(p.main_homes, std::max(0, t->n_expert_ - std::min(p.peer_slots, t->n_expert_)));
        const uint64_t cap_places =
            p.any_per_expert
                ? core::policy::v8_cap_places(t->n_expert_, p.main_homes, p.peer_slots, slice_room, p.compact_ram_total,
                                              p.one_each_ram, t->main_homes_bytes(p, eff_main))
                : (p.one_each_ram > 0 ? slice_room / p.one_each_ram : 0);
        ram_cap[c] = t->s_.keep_homes ? 0
                     : t->s_.diag_tier_ram >= 0 ? -1
                     : p.unified ? 0
                     : ram_given ? -1
                     : (int) std::min<uint64_t>(cap_places > 0 ? cap_places - 1 : 0, 1u << 20);
    }

    auto pool_room = [&](int dev) -> uint64_t {
        const core::OnDevice on(dev);
        size_t own_free = 0, own_total = 0;
        if (!core::nvml_device_memory(own_free, own_total)) return usable;
        size_t rt_free = 0, rt_total = 0;
        if (cudaMemGetInfo(&rt_free, &rt_total) != cudaSuccess) {
            (void) cudaGetLastError();
            return usable;
        }
        const uint64_t shared = rt_total > own_total ? rt_total - own_total : 0;
        const uint64_t pool = core::unified_pool_available(std::min(shared, avail), std::min(own_free, own_total),
                                                           platform::available_commit());
        const uint64_t free = std::min<uint64_t>(pool, rt_free);
        const uint64_t eff_res = platform::effective_ram_reserve(hm, ram_reserve, true);
        return free > eff_res ? free - eff_res : 0;
    };
    auto ram_avail_host = [&](uint64_t host_usable) -> uint64_t {
        if (!any_unified) return host_usable;
        uint64_t commit = 0, ures = 0;
        int udev = stages[0].device;
        for (size_t c = 0; c < ns; ++c) {
            if (!probes[c].unified) continue;
            udev = stages[c].device;
            commit += stages[c].tier->homes_commit(probes[c], probes[c].main_homes);
            ures = std::max(ures, probes[c].unified_gpu_reserve);
        }
        return std::min(host_usable, core::policy::unified_ram_available_bytes(pool_room(udev), commit, ures));
    };

    auto demand_for_stage = [&](size_t c, bool want_copies) -> uint64_t {
        const ExpertTier* t = stages[c].tier;
        const OpenProbe& p = probes[c];
        if (t->s_.diag_tier_ram >= 0) {
            const int d = std::min(t->s_.diag_tier_ram, t->n_expert_);
            if (d <= 0) return 0;
            const int left = t->n_expert_ - std::min(p.peer_slots, t->n_expert_);
            const int dev_homes = std::min(t->n_expert_, p.main_homes + p.peer_slots);
            if (p.any_per_expert && d >= left && p.peer_slots == 0) return p.compact_ram_total;
            if (p.any_per_expert && dev_homes > 0 && d >= left - std::min(p.main_homes, left))
                return t->cold_ram_bytes(dev_homes);
            return (uint64_t) (d + 1) * p.one_each_ram;
        }
        const int left = t->n_expert_ - std::min(p.peer_slots, t->n_expert_);
        const int homed = std::min(p.main_homes, left);
        const int need = want_copies ? left : (left - homed);
        if (need <= 0) return 0;
        if (p.any_per_expert) {
            if (want_copies && p.peer_slots == 0) return p.compact_ram_total;
            const int dev_homes = want_copies ? std::min(p.peer_slots, t->n_expert_)
                                              : std::min(t->n_expert_, p.main_homes + p.peer_slots);
            return dev_homes > 0 ? t->cold_ram_bytes(dev_homes) : p.compact_ram_total;
        }
        return (uint64_t) (need + 1) * p.one_each_ram;
    };

    auto slots_for_budget = [&](size_t c, uint64_t budget_b) -> int {
        const ExpertTier* t = stages[c].tier;
        const OpenProbe& p = probes[c];
        if (t->s_.diag_tier_ram >= 0) return std::min(t->s_.diag_tier_ram, t->n_expert_);
        if (p.one_each_ram == 0 || budget_b == 0) return 0;
        const int dev_homes = std::min(t->n_expert_, p.main_homes + p.peer_slots);
        const uint64_t cold_ram_total = (p.any_per_expert && dev_homes > 0) ? t->cold_ram_bytes(dev_homes) : 0;
        if (p.any_per_expert && budget_b >= p.compact_ram_total) return t->n_expert_;
        if (p.any_per_expert && dev_homes > 0 && budget_b >= cold_ram_total) return t->n_expert_ - dev_homes;
        if (!t->ram_class_caps_.empty()) return t->tiered_ram_places(budget_b, dev_homes);
        const uint64_t places = budget_b / p.one_each_ram;
        const uint64_t slots = places > 0 ? places - 1 : 0;
        return (int) std::min<uint64_t>(slots, (uint64_t) t->n_expert_);
    };

    std::vector<uint64_t> demand(ns, 0);
    std::vector<int> ram_slots(ns, 0);
    std::vector<core::policy::Homes> homes(ns);

    auto plan_ram = [&]() {
        const uint64_t avail_room = core::ram_tier_room(ram_avail_host(usable), plan_extra + tier_extra, true);
        const uint64_t effective_room = shared_budget > 0 ? std::min(avail_room, shared_budget) : avail_room;

        bool explicit_copies_fit = false;
        if (ram_given && !any_diag_ram) {
            uint64_t copies_sum = 0;
            bool any_neg = false;
            for (size_t c = 0; c < ns; ++c) {
                const bool want_c = ram_cap[c] < 0;
                any_neg = any_neg || want_c;
                const uint64_t d = demand_for_stage(c, want_c);
                copies_sum = d > UINT64_MAX - copies_sum ? UINT64_MAX : copies_sum + d;
            }
            explicit_copies_fit = any_neg && copies_sum <= effective_room;
        }

        std::vector<core::policy::SplitRamStage> split_in(ns);
        for (size_t c = 0; c < ns; ++c) {
            const ExpertTier* t = stages[c].tier;
            const OpenProbe& p = probes[c];
            const int left = t->n_expert_ - std::min(p.peer_slots, t->n_expert_);
            const int homed = std::min(p.main_homes, left);
            const bool want_copies = ram_cap[c] < 0 ? explicit_copies_fit : (ram_cap[c] >= left + homed);
            demand[c] = demand_for_stage(c, want_copies);
            split_in[c] = {demand[c], p.one_each_ram};
        }
        std::vector<uint64_t> budgets = core::policy::split_ram_budgets(split_in, effective_room);
        // lab: LAB_RAM_EVEN=x: RAM's places go (x of the way, 1: all) to the layers whose card holds fewer, so that every layer has the same number of experts at hand on its card and in RAM together
        static const double even = [] { const char* v = std::getenv("LAB_RAM_EVEN"); return v != nullptr ? std::atof(v) : 0.0; }();
        if (even > 0.0 && ns > 1) {
            double bytes = 0.0, one = 0.0;
            for (size_t c = 0; c < ns; ++c) bytes += (double) budgets[c] + (double) card_places[c] * (double) probes[c].one_each_ram, one += (double) probes[c].one_each_ram;
            double given = 0.0, all = 0.0;
            std::vector<double> want(ns, 0.0);
            for (size_t c = 0; c < ns; ++c) {
                const double full = std::max(2.0, bytes / one - (double) card_places[c]) * (double) probes[c].one_each_ram;
                want[c] = (1.0 - even) * (double) budgets[c] + even * full;
                given += want[c], all += (double) budgets[c];
            }
            for (size_t c = 0; c < ns; ++c) budgets[c] = (uint64_t) (want[c] * std::min(1.0, all / given));
            basalt::log::info("basalt generate", "lab: experts a layer on the cards %d and %d, places in RAM %.1f and %.1f", card_places[0], card_places[1],
                              (double) budgets[0] / (double) probes[0].one_each_ram, (double) budgets[1] / (double) probes[1].one_each_ram);
        }
        // lab: LAB_RAM_FIRST=x: x of RAM's places (0.59) go to the first card's layers, the rest to the second's: the early layers of a prompt miss two to three times as often, and the first card's bus is the quick one
        static const double ram_first = [] { const char* v = std::getenv("LAB_RAM_FIRST"); return v != nullptr ? std::atof(v) : 0.0; }();
        if (ram_first > 0.0 && ram_first < 1.0 && ns == 2) {
            const uint64_t all = budgets[0] + budgets[1], first = std::min<uint64_t>((uint64_t) (ram_first * (double) all), all - std::min(all, 8 * probes[1].one_each_ram));
            budgets = {first, all - first};
            basalt::log::info("basalt generate", "lab: places in RAM %.1f and %.1f a layer", (double) first / (double) probes[0].one_each_ram, (double) (all - first) / (double) probes[1].one_each_ram);
        }
        for (size_t c = 0; c < ns; ++c) {
            const ExpertTier* t = stages[c].tier;
            const OpenProbe& p = probes[c];
            ram_slots[c] = slots_for_budget(c, budgets[c]);
            homes[c] = core::policy::plan_homes(t->n_expert_, p.main_homes, p.peer_slots, ram_slots[c], ram_cap[c]);
        }
    };

    plan_ram();

    bool any_file = false;
    for (size_t c = 0; c < ns; ++c) any_file = any_file || homes[c].file > 0;
    if (any_file) {
        for (size_t c = 0; c < ns; ++c) {
            const ExpertTierSpec& sp = stages[c].tier->s_;
            if (sp.host.set_ring && !sp.host.set_ring(sp.ring_pieces, err)) return false;
        }
        usable = read_usable();
        if (any_unified) {
            std::map<int, uint64_t> ref_vram;
            for (size_t c = 0; c < ns; ++c) {
                if (!probes[c].unified) continue;
                const core::OnDevice on(stages[c].device);
                uint64_t fb = 0, tb = 0;
                std::string why;
                if (core::device_memory(-1, fb, tb, why)) {
                    fb = fb > ref_vram[stages[c].device] ? fb - ref_vram[stages[c].device] : 0;
                    probes[c].free_b = fb;
                    probes[c].main_homes = std::min(probes[c].main_homes, stages[c].tier->main_homes_in(probes[c], fb));
                    if (stages[c].tier->cap_per_layer_ >= 0)
                        probes[c].main_homes = (int) std::min<int64_t>(probes[c].main_homes, stages[c].tier->cap_per_layer_);
                }
                ref_vram[stages[c].device] += stages[c].tier->main_homes_bytes(probes[c], probes[c].main_homes);
            }
        }
        core::FileCache cache;
        uint64_t total_want = 0;
        for (size_t c = 0; c < ns; ++c) {
            const ExpertTier* t = stages[c].tier;
            for (int l = 0; l < t->n_layers_; ++l)
                cache.layer_bytes = std::max<uint64_t>(cache.layer_bytes, t->layer_bytes(l));
            total_want = demand[c] > UINT64_MAX - total_want ? UINT64_MAX : total_want + demand[c];
        }
        // A resident budget caps the RAM tier, but need not leave enough room for the cache.
        // lab: LAB_LAND: every read of an expert goes around the file cache, so beside a budget nothing is kept for it.
        const bool uncached = ram_given && std::getenv("LAB_LAND") != nullptr;
        if (!any_diag_ram && (!any_unified || !ram_given) && !uncached) {
            const uint64_t ram_avail = ram_avail_host(usable);
            const uint64_t keep = core::pinned_cache_keep(
                core::file_cache_keep(ram_avail, ram_avail_host(usable_phys), plan_extra, true, total_want, cache),
                hm.available - hm.pinnable);
            uint64_t extra = keep;
            if (any_unified) {
                uint64_t beside = 0;
                for (size_t c = 0; c < ns; ++c)
                    if (probes[c].unified)
                        beside = std::max(beside, stages[c].tier->homes_room(probes[c], probes[c].main_homes));
                extra = keep > beside ? keep - beside : 0;
            }
            tier_extra = extra;
        } else {
            tier_extra = 0;
        }
        plan_ram();
    }

    uint64_t total_est_ram = 0;
    std::vector<uint64_t> est_ram(ns, 0);
    for (size_t c = 0; c < ns; ++c) {
        const ExpertTier* t = stages[c].tier;
        const OpenProbe& p = probes[c];
        const core::policy::Homes& h = homes[c];
        const bool use_compact_est = p.any_per_expert && h.ram > 0 && h.file == 0;
        const uint64_t ram_extra = (h.file == 0 && h.main == 0 && h.peer == 0) ? 0 : 1;
        est_ram[c] = h.ram == 0 ? 0
                     : use_compact_est
                           ? ((h.main + h.peer) > 0 ? t->cold_ram_bytes(h.main + h.peer) : p.compact_ram_total)
                     : h.file > 0 && !t->ram_class_caps_.empty()
                           ? t->tiered_ram_bytes_for(h, t->base_counts_for(h.main > 0 ? h.main : p.copies, h.main == 0))
                           : ((uint64_t) h.ram + ram_extra) * p.one_each_ram;
        total_est_ram += est_ram[c];
    }
    const uint64_t eff_ram_reserve = platform::effective_ram_reserve(hm, ram_reserve, true);
    const uint64_t ram_floor =
        eff_ram_reserve + plan_extra + tier_extra + (total_est_ram > 0 ? core::pin_tracking_bytes(total_est_ram) : 0);
    const uint64_t planned_before = reads.planned_ram_bytes;
    reads.planned_ram_bytes += total_est_ram;
    if (reads.planned_ram_bytes > free_raw)
        basalt::log::warn("basalt generate",
                          "the expert tiers plan %lld MiB of RAM between them; %lld MiB is free - the load will run "
                          "past the free RAM and the guard will stop it (%lld MiB planned before this tier)",
                          (long long) (reads.planned_ram_bytes >> 20), (long long) (free_raw >> 20),
                          (long long) (planned_before >> 20));
    const uint64_t avail_ram_room = core::ram_tier_room(ram_avail_host(usable), plan_extra + tier_extra, true);
    int total_file = 0;
    for (size_t c = 0; c < ns; ++c) total_file += homes[c].file;
    if (core::policy::resident_budget_limited_by_ram(shared_budget, avail_ram_room, total_file, any_diag_ram))
        basalt::log::warn("basalt generate",
                          "--resident-budget-gib %.2f: limiting the RAM expert tier to %.1f GiB "
                          "to leave the RAM floor free",
                          (double) shared_budget / 1073741824.0, (double) avail_ram_room / 1073741824.0);
    const bool commit_short = hm.commit_short();   // "free" is then the free commit charge, which bounds the reading
    basalt::log::info("basalt generate", "RAM floor %.1f GiB of %.1f GiB free%s%s", (double) ram_floor / 1073741824.0,
                      (double) avail / 1073741824.0, commit_short ? " commit charge" : "",
                      commit_short ? (platform::commit_headroom_note() + "; a larger page file raises it").c_str()
                                   : "");

    for (size_t c = 0; c < ns; ++c) {
        const core::OnDevice on(stages[c].device);
        if (!stages[c].tier->finish_open(probes[c], homes[c], ram_slots[c], ram_cap[c], avail, usable, eff_ram_reserve,
                                         tier_extra, est_ram[c], ram_given, /*log_ram_floor=*/false, commit_short,
                                         reads, err))
            return false;
    }
    return true;
}

}  // namespace basalt::core
