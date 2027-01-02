// src/core/expert_tier.cpp - the routed-expert tiers.
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/clock.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/exact_slots.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"

#include "basalt/core/load_progress.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include <cstdio>
#include <optional>

#include "basalt/core/expert_source.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "expert_tier_internal.hpp"

namespace basalt::core {

ExpertTier::ExpertTier(ExpertTierSpec spec) : s_(std::move(spec)) { unique_active_ = s_.unique_homes; }

ExpertTier::~ExpertTier() {
    const core::OnDevice on(device_);
    if (ram_backing_.joinable()) {   // a start that failed before land_ram()
        ram_backing_stop_ = true;
        ram_backing_.join();
    }
    drain_direct_pending();
    std::string read_err;
    finish_reads(read_err);   // the reads write into the RAM tier or staging ring freed below
    wait_stage_all();
    finish_deferred_restore(/*cancel_queued=*/true);
    if (file_.data() != nullptr) platform::ram_guard_reclaim_view(nullptr, 0);   // before the view is unmapped
    report("final");
    if (copy_stream_) issue(-1, kAllPieces);
    if (!peer_moves_.empty()) {   // every card: an idle card's sync is cheap, a skipped one leaves a copy in flight
        std::string e;
        for (const auto& p : peers_) p->read_wait(e);
    }
    if (copy_stream_) cudaStreamSynchronize(copy_stream_);
    if (out_stream_) cudaStreamSynchronize(out_stream_);
    if (fetch_stream_) cudaStreamSynchronize(fetch_stream_);
    for (cudaEvent_t e : events_) cudaEventDestroy(e);
    for (cudaEvent_t e : out_events_) cudaEventDestroy(e);
    if (fetch_ev_) cudaEventDestroy(fetch_ev_);
    close_fetch_scratch();
    close_direct_staging();
    close_promo_stage();
    if (gap_ev_) cudaEventDestroy(gap_ev_);
    if (copy_stream_) cudaStreamDestroy(copy_stream_);
    if (out_stream_) cudaStreamDestroy(out_stream_);
    if (fetch_stream_) cudaStreamDestroy(fetch_stream_);
    for (size_t l = 0; l < ram_.size(); ++l) {
        if (ram_[l] == nullptr) continue;
        if (l < ram_pins_.size()) core::unpin_ram(ram_[l], ram_pins_[l]);
    }
    ram_allocations_.clear();
    (void) core::vmm::release_range(ram_range_, ram_range_bytes_);
    if (shared_held_) {   // after the unpins above: the registrations name the shared mapping
        shared_ram_.close();
        shared_held_ = false;
    }
    platform::free_aligned(act_);
    if (held_ev_) {
        cudaEventSynchronize(held_ev_);
        cudaEventDestroy(held_ev_);
    }
    cudaFree(held_dev_);
    cudaFreeHost(held_pin_);
    cudaFree(route_counts_);
    cudaFree(zero_row_);
}

uint64_t ExpertTier::least_free(const ExpertTierSpec& spec, const Reserve& reserve) {
    uint64_t one_each = 0;   // one slot in every layer, as open() counts it
    for (const ExpertTierSpec::Layer& e : spec.layers) one_each += (e.blob_bytes + 255) / 256 * 256;
    const uint64_t asked_free = (uint64_t) spec.vram_reserve_mib << 20;
    uint64_t eff_ram_reserve = platform::ram_reserve();
    if (core::current_device_unified_memory()) {
        platform::HostMemory hm;
        if (platform::host_available_memory(hm))
            eff_ram_reserve = platform::effective_ram_reserve(hm, eff_ram_reserve, true);
    }
    const uint64_t vram_floor = core::current_device_unified_memory() ? std::max(asked_free, eff_ram_reserve) : asked_free;
    return reserve.copies + vram_floor + (uint64_t) std::max(spec.top_k, 1) * one_each;
}

bool ExpertTier::probe_open(const Reserve& reserve, float* h_rows, uint64_t planned_vram_on_dev, OpenProbe& p,
                            std::string& err) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = s_.gpus.cards.empty() ? 0 : s_.gpus.cards[0].device;
    device_ = dev;
    p.device = dev;
    p.reserve = reserve;
    n_layers_ = s_.n_layers;
    n_expert_ = s_.n_expert;
    unique_active_ = s_.unique_homes;
    for (int l = 0; l < n_layers_; ++l) {
        const ExpertTierSpec::Layer& e = s_.layers[(size_t) l];
        const uint64_t aligned = (e.blob_bytes + 255) / 256 * 256;
        p.one_each += aligned;
        p.one_each_ram += e.blob_bytes;
        p.max_blob = std::max(p.max_blob, aligned);
        p.any_per_expert = p.any_per_expert || has_per_expert(l);
        p.compact_ram_total += layer_bytes(l);
    }
    fetch_scratch_max_blob_ = p.max_blob;
    // On platforms with bounded host registration, hold a temporary VRAM guard matching fetch_scratch across
    // open_base()/load_ram() so large host VMM mappings do not starve peer/split device allocations, then release it
    // before attach()/open_fetch_scratch().
    if constexpr (platform::kBoundHostRegistration) {
        if (s_.fetch_scratch > 0 && p.max_blob > 0) {
            if (cudaMalloc(&p.early_vram_guard, (size_t) s_.fetch_scratch * (size_t) p.max_blob) != cudaSuccess) {
                (void) cudaGetLastError();
                p.early_vram_guard = nullptr;
            }
        }
    }
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    free_b = free_b > planned_vram_on_dev ? free_b - planned_vram_on_dev : 0;
    p.free_b = free_b;
    one_each_ = p.one_each;
    if (!load_rank(err)) return false;
    if (p.any_per_expert) init_ram_classes();
    p.unified = core::current_device_unified_memory();
    p.ram_reserve = platform::ram_reserve();
    p.eff_ram_reserve = p.ram_reserve;
    if (p.unified) {
        platform::HostMemory hm0;
        if (platform::host_available_memory(hm0))
            p.eff_ram_reserve = platform::effective_ram_reserve(hm0, p.ram_reserve, true);
    }
    const uint64_t asked_free = (uint64_t) s_.vram_reserve_mib << 20;
    p.vram_floor = p.unified ? std::max(asked_free, p.eff_ram_reserve) : asked_free;
    const uint64_t plan_extra = core::plan_reserve(p.ram_reserve) - p.ram_reserve;
    uint64_t pin_map_reserve = 0;
    {
        platform::HostMemory hm0;
        if (s_.diag_tier_ram != 0 && platform::host_available_memory(hm0)) {
            const uint64_t room = core::ram_tier_room(hm0, p.ram_reserve, true, plan_extra);
            pin_map_reserve = core::pin_map_reserve_bytes(room, s_.resident_budget, p.compact_ram_total);
        }
    }
    auto main_room = [&](uint64_t room) { return room > pin_map_reserve ? room - pin_map_reserve : 0; };
    p.copies = copies_in(p, main_room(free_b + floor_credit(p, reserve.copies)));
    p.main_homes = main_homes_in(p, main_room(free_b + floor_credit(p, reserve.homes)));
    start_floor_ = free_floor_ = p.vram_floor;
    if (s_.expert_cache > 0) {
        cap_per_layer_ = s_.expert_cache / n_layers_;
        exact_per_layer_ = std::min<int64_t>(cap_per_layer_, n_expert_);   // honoured or refused (plan_ext), never trimmed
    }
    if (s_.diag_tier_vram >= 0)
        cap_per_layer_ = cap_per_layer_ >= 0 ? std::min<int64_t>(cap_per_layer_, s_.diag_tier_vram) : s_.diag_tier_vram;
    if (cap_per_layer_ >= 0) {
        p.copies = (int) std::min<int64_t>(p.copies, cap_per_layer_);
        p.main_homes = (int) std::min<int64_t>(p.main_homes, cap_per_layer_);
    }
    const int orig_main = p.main_homes, orig_copies = p.copies;

    // The second cards (model::PeerHooks): each owns a block of layers and holds that block's second-card homes, so every
    // layer has one. They open here, before the prompt buffers and the RAM reading below, so the RAM tier sees their host
    // buffers; a card that would hold nothing is refused there, not left idle.
    layer_card_.assign((size_t) n_layers_, 0);
    peer_rows_ = h_rows;
    main_homes_ = orig_main;
    peer_compact_ = false;
    peer_init_room_.clear();
    if (!peer_open(s_.gpus, err, pin_map_reserve)) return false;
    for (const auto& peer : peers_)
        peer_init_room_.push_back(peer->room() > pin_map_reserve ? peer->room() - pin_map_reserve : 0);
    p.uniform_peer_slots = peers_.empty() ? 0 : split_.on() ? split_.total() : peer_placement().homes;
    int baseline_peer = p.uniform_peer_slots;
    if (p.any_per_expert && !peers_.empty()) {
        const int est_off = std::min(n_expert_, s_.keep_homes ? orig_main : orig_copies);
        baseline_peer = std::max(p.uniform_peer_slots, peer_compact_count(p, std::vector<int>((size_t) n_layers_, est_off)));
    }
    p.peer_slots = baseline_peer;
    if (uses_unique_homes()) {
        // A copies-only tier's room is the main card's whole expert arena. Reuse that arena for unique homes and leave
        // no copy slots when the baseline tier spills; when every expert already fits in RAM, keep the baseline homes
        // and prompt room, and skip the runway that would otherwise push experts to the file.
        bool spills = true;
        platform::HostMemory hm_room;
        if (s_.diag_tier_ram < 0 && s_.diag_tier_vram < 0 && platform::host_available_memory(hm_room)) {
            const uint64_t room = core::ram_tier_room(hm_room, p.ram_reserve, true, plan_extra);
            const int homed = std::min(n_expert_, orig_main + std::min(baseline_peer, n_expert_));
            spills = cold_ram_bytes(homed) > room;
        }
        if (!spills) {
            unique_active_ = false;
            unique_main_base_ = unique_main_extra_ = 0;
        } else {
            unique_main_base_ = orig_main;
            p.main_homes = std::max(orig_main, orig_copies);
            unique_main_extra_ = p.main_homes - unique_main_base_;
            p.copies = 0;
            main_homes_ = p.main_homes;
            if (p.any_per_expert && !peers_.empty()) {
                // Unique homes put the former copy slots ahead of the peer block; pick the peer slots from that order
                // and repeat until the count and the order agree, so the peer opens exactly the slots it chose.
                const std::vector<int32_t> base_rank = rank_;
                auto apply = [&](int peer_slots) {
                    rank_ = base_rank;
                    core::policy::Homes hint;
                    hint.main = p.main_homes;
                    hint.peer = peer_slots;
                    reorder_unique_ranks(hint);
                    p.ranked_bytes.clear();
                };
                int peer_slots = p.uniform_peer_slots;
                for (int iter = 0; iter < 4; ++iter) {
                    apply(peer_slots);
                    const int next = std::max(p.uniform_peer_slots,
                                              peer_compact_count(p, std::vector<int>((size_t) n_layers_, p.main_homes)));
                    if (next == peer_slots) break;
                    peer_slots = next;
                }
                apply(peer_slots);
                p.peer_slots = peer_slots;
            } else {
                core::policy::Homes hint;
                hint.main = p.main_homes;
                reorder_unique_ranks(hint);
                p.ranked_bytes.clear();
            }
        }
    }
    // the image encoder's cuBLAS handle takes host memory when created, so it is taken before the reading
    if (s_.host.open && !s_.host.open(err)) return false;
    host_bytes_ = s_.host.bytes ? s_.host.bytes() : 0;
    if (p.unified && s_.host.open && core::device_memory(-1, free_b, total_b, why)) {
        free_b = free_b > planned_vram_on_dev ? free_b - planned_vram_on_dev : 0;
        p.free_b = free_b;
        p.main_homes = std::min(p.main_homes, main_homes_in(p, free_b));
        p.copies = std::min(p.copies, copies_in(p, free_b));
        if (cap_per_layer_ >= 0) {
            p.main_homes = (int) std::min<int64_t>(p.main_homes, cap_per_layer_);
            p.copies = (int) std::min<int64_t>(p.copies, cap_per_layer_);
        }
    }
    p.unified_gpu_reserve = reserve.homes +
                             (p.unified && p.vram_floor > p.eff_ram_reserve ? p.vram_floor - p.eff_ram_reserve : 0);
    const uint64_t copies_b = p.copies > 0
        ? (p.any_per_expert ? tiered_base_bytes(p.copies, /*allow_weighted=*/true) : (uint64_t) p.copies * p.one_each)
        : 0;
    p.planned_vram_bytes = std::max(main_homes_bytes(p, p.main_homes), copies_b);
    return true;
}

bool ExpertTier::open(const Reserve& reserve, float* h_rows, core::LoadPlan& reads, std::string& err) {
    OpenProbe p;
    if (!probe_open(reserve, h_rows, /*planned_vram_on_dev=*/0, p, err)) return false;

    platform::HostMemory hm;
    uint64_t free_raw = 0, avail = 0, usable_phys = 0;   // usable_phys drops the commit bound (file cache takes no commit)
    // A split tier's sibling plans before this one and its spans commit only when the load reads them, so the OS still
    // shows the RAM they will take: the free RAM a tier sizes itself against is less what the tiers before this one
    // planned (0 for the first tier, so a single tier's own reading is unchanged).
    auto read_usable = [&] {
        const bool ok = platform::host_available_memory(hm);
        free_raw = ok ? hm.pinnable : 0;
        avail = free_raw > reads.planned_ram_bytes ? free_raw - reads.planned_ram_bytes : 0;
        const uint64_t usable_now = ok ? platform::ram_usable(hm, p.ram_reserve, true) : 0;
        const uint64_t phys_now = ok ? platform::ram_usable(hm.physical(), p.ram_reserve, true) : 0;
        usable_phys = phys_now > reads.planned_ram_bytes ? phys_now - reads.planned_ram_bytes : 0;
        return usable_now > reads.planned_ram_bytes ? usable_now - reads.planned_ram_bytes : 0;
    };
    uint64_t tier_extra = 0;   // process-local file-cache keep once experts stay in the file
    uint64_t usable = read_usable();
    const uint64_t plan_extra = core::plan_reserve(p.ram_reserve) - p.ram_reserve;
    // On a unified-memory GPU, GPU allocations and host RAM can draw from one
    // physical pool: main_homes is not allocated yet, so subtract its planned bytes and full-context prompt reserve
    // before sizing the RAM tier, and keep homes on the GPU rather than duplicating every expert into copies-only.
    // Subtract only the excess of vram_floor over the effective RAM reserve here since `usable` already deducts it.
    // The homes' bytes count the staging of the experts they leave off the card, so a count that falls later (the file
    // ring, the carve) adds the staging it moves off.
    auto pool_room = [&]() -> uint64_t {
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
        return free > p.eff_ram_reserve ? free - p.eff_ram_reserve : 0;
    };
    auto ram_avail_for = [&](uint64_t host_usable, int homes) -> uint64_t {
        if (!p.unified) return host_usable;
        return std::min(host_usable, core::policy::unified_ram_available_bytes(pool_room(), homes_commit(p, homes),
                                                                              p.unified_gpu_reserve));
    };
    // `slack` > 0: the tier leaves experts in the file, so its places are a cache's and never the experts' exact sizes
    auto places_in = [&](uint64_t bytes, int dev_homes, uint64_t cold_ram_total, uint64_t slack) {
        const uint64_t room = core::ram_tier_room(bytes, plan_extra + tier_extra, true);
        const bool exact = p.any_per_expert && slack == 0;
        if (exact && room >= p.compact_ram_total) return (uint64_t) n_expert_;
        if (exact && dev_homes > 0 && room >= cold_ram_total) return (uint64_t) (n_expert_ - dev_homes);
        if (!ram_class_caps_.empty()) return (uint64_t) tiered_ram_places(room, dev_homes);
        const uint64_t places = room / ram_each(p, slack);
        return places > 0 ? places - 1 : 0;
    };
    const bool ram_given = s_.resident_budget > 0 || s_.diag_tier_ram >= 0;
    auto ram_in = [&] {
        const int dev_homes = std::min(n_expert_, p.main_homes + p.peer_slots);
        const uint64_t cold_ram_total = (p.any_per_expert && dev_homes > 0) ? cold_ram_bytes(dev_homes) : 0;
        const uint64_t ram_avail = ram_avail_for(usable, p.main_homes);
        if (s_.diag_tier_ram >= 0) return std::min(s_.diag_tier_ram, n_expert_);
        return core::policy::ram_slots_with_slack(n_expert_ - dev_homes, [&](uint64_t slack) {
            const int slots = (int) std::min<uint64_t>(places_in(ram_avail, dev_homes, cold_ram_total, slack), (uint64_t) n_expert_);
            if (s_.resident_budget == 0) return slots;
            const bool exact = p.any_per_expert && slack == 0;
            uint64_t b_slots = !ram_class_caps_.empty() ? (uint64_t) tiered_ram_places(s_.resident_budget, dev_homes)
                                                        : s_.resident_budget / ram_each(p, slack);
            if (exact && s_.resident_budget >= p.compact_ram_total) b_slots = (uint64_t) n_expert_;
            else if (exact && dev_homes > 0 && s_.resident_budget >= cold_ram_total)
                b_slots = std::max(b_slots, (uint64_t) (n_expert_ - dev_homes));
            return std::min(slots, (int) std::min<uint64_t>(b_slots, (uint64_t) n_expert_));
        });
    };
    // what the machine can give the tier whatever else runs: its RAM (or the container's) less the engine's own buffers.
    // The home-versus-copies choice reads this alone, so the cache state at start never moves it.
    // In --gpu-mode split each card's tier holds only n_layers_ of s_.profile_layers MoE layers, so one_each_ram is
    // that slice's size; share the machine's whole expert RAM room proportionally across the slices so split tiers do
    // not each claim the whole host RAM and falsely switch from VRAM homes to copies-only.
    const uint64_t whole_room = core::ram_tier_room(hm.capacity(platform::total_physical_memory()), p.ram_reserve,
                                                    true, host_bytes_ + plan_extra);
    const uint64_t slice_room = core::policy::split_ram_share(whole_room, n_layers_, s_.profile_layers);
    const int eff_main = std::min(p.main_homes, std::max(0, n_expert_ - std::min(p.peer_slots, n_expert_)));
    const uint64_t cap_places =
        p.any_per_expert
            ? core::policy::v8_cap_places(n_expert_, p.main_homes, p.peer_slots, slice_room, p.compact_ram_total,
                                          p.one_each_ram, main_homes_bytes(p, eff_main))
            : slice_room / p.one_each_ram;
    // Keep GPU homes on unified memory unless a diagnostic requests a specific RAM tier.
    const int ram_cap = (s_.keep_homes || uses_unique_homes()) ? 0
                        : s_.diag_tier_ram >= 0 ? -1
                        : p.unified ? 0
                        : ram_given ? -1
                        : (int) std::min<uint64_t>(cap_places > 0 ? cap_places - 1 : 0, 1u << 20);
    auto unique_runway = [&](core::policy::Homes& h) {
        if (!uses_unique_homes()) return;
        unique_swap_ = 0;
        if (h.ram > 1) {
            // Places per layer for the prompt's swap runway: enough to lend the deepest slots at the full context; each
            // place is sized to the slot capacity in load_ram(). Keep a runway whenever RAM room allows: with every expert
            // resident, a prompt that borrows would otherwise fall to the copies lend, which drops unique homes that have
            // no RAM copy and leaves the tier inconsistent. Leave at least one RAM home so small RAM tiers still have a
            // runway.
            unique_swap_ = std::min(20, std::max(0, h.ram - 2));
            if (unique_swap_ > 0) {
                const int drop = std::min(h.ram, unique_swap_ + 1);
                h.ram -= drop;
                h.file += drop;
            }
        }
        // With no runway the prompt cannot borrow the promoted copy slots; keep them from spending the prompt's reserve
        // beside homes. Put the excess off the card into the file tier that will back them.
        if (unique_swap_ == 0 && unique_main_extra_ > 0 && h.main > unique_main_base_) {
            const int excess = std::min(h.main - unique_main_base_, unique_main_extra_);
            h.main -= excess;
            h.file += excess;
            unique_main_extra_ -= excess;
            p.main_homes = h.main;
        }
    };
    shared_probe(p.unified, p.main_homes, p.peer_slots, ram_cap, hm, usable, p.ram_reserve, plan_extra, ram_in);
    int ram_slots = shared_held_ ? n_expert_ : ram_in();
    core::policy::Homes homes = homes_;
    unique_runway(homes);
    if (homes.file > 0 && shared_held_) {
        // The runway pushed a complete shared-RAM placement into the file; sharing needs every expert in RAM.
        shared_ram_.close();
        shared_held_ = false;
        shared_owner_ = false;
    }
    if (homes.file > 0) {   // experts stay in the file: the ring of its reads takes RAM before the tier is sized
        if (s_.host.set_ring && !s_.host.set_ring(s_.ring_pieces, err)) return false;
        usable = read_usable();
        uint64_t fb = 0, tb = 0;
        std::string why;
        if (p.unified && core::device_memory(-1, fb, tb, why)) {
            p.free_b = fb;
            p.main_homes = std::min(p.main_homes, main_homes_in(p, fb));
            if (cap_per_layer_ >= 0) p.main_homes = (int) std::min<int64_t>(p.main_homes, cap_per_layer_);
        }
        core::FileCache cache;
        for (int l = 0; l < n_layers_; ++l) cache.layer_bytes = std::max<uint64_t>(cache.layer_bytes, layer_bytes(l));
        // A resident budget caps the RAM tier, but need not leave enough room for the cache.
        if (s_.diag_tier_ram < 0 && (!p.unified || !ram_given)) {
            const uint64_t ram_avail = ram_avail_for(usable, p.main_homes);
            const int dev_h = std::min(n_expert_, p.main_homes + p.peer_slots);
            const uint64_t want_bytes = p.any_per_expert ? (dev_h > 0 ? cold_ram_bytes(dev_h) : p.compact_ram_total)
                                                         : (uint64_t) (homes.ram + homes.file + 1) * p.one_each_ram;
            const uint64_t keep = core::pinned_cache_keep(
                core::file_cache_keep(ram_avail, ram_avail_for(usable_phys, p.main_homes), plan_extra, true, want_bytes, cache),
                hm.available - hm.pinnable);
            // On unified memory, what the homes leave free is already free in the same pool for prompts/page cache; only
            // keep any file-cache requirement beyond it.
            const uint64_t beside = homes_room(p, p.main_homes);
            tier_extra = p.unified ? (keep > beside ? keep - beside : 0) : keep;
        }
        // On unified memory, when experts spill to the file and the caller fetches misses through fetch()/await_fetch()
        // (!keep_homes) without an explicit RAM tier cap, stream file misses through a small shared device-accessible
        // host staging ring directly into permanent VRAM slots, bypassing the per-layer RAM cache.
        const bool want_direct_ssd = p.unified && !s_.keep_homes && s_.diag_tier_ram <= 0 && p.max_blob > 0 &&
                                     (homes.ram == 0 || (cap_per_layer_ < 0 && s_.resident_budget == 0));
        if (want_direct_ssd && open_direct_staging(p.max_blob)) {
            direct_vram_ssd_ = true;
            uint64_t direct_free = 0, direct_total = 0;
            std::string direct_why;
            if (core::device_memory(-1, direct_free, direct_total, direct_why)) {
                p.main_homes = std::min(p.main_homes, main_homes_in(p, direct_free));
                if (cap_per_layer_ >= 0) p.main_homes = (int) std::min<int64_t>(p.main_homes, cap_per_layer_);
            }
            ram_slots = 0;
            homes = core::policy::plan_homes(n_expert_, p.main_homes, p.peer_slots, /*ram_slots=*/0, ram_cap);
            if (homes.file == 0) {
                direct_vram_ssd_ = false;
                close_direct_staging();
            }
        } else {
            // Fall back to carving a small pinned RAM cache from main_homes (e.g., keep_homes callers or explicit
            // --diag-tier-ram > 0) so async reads and VRAM promotion stay active.
            if (p.unified && s_.diag_tier_ram != 0) {
                const int left = n_expert_ - std::min(p.peer_slots, n_expert_);
                const int min_main = std::max(s_.top_k, 1);
                const uint64_t one_place = ram_each(p, core::policy::kPlaceSlack);
                int want_ram = 0;
                if (s_.diag_tier_ram > 0) {
                    want_ram = std::min(left, s_.diag_tier_ram);
                } else {
                    want_ram = core::policy::unified_file_cache_slots(n_expert_, p.main_homes, p.peer_slots, s_.top_k);
                    if (s_.resident_budget > 0)
                        want_ram = (int) std::min<uint64_t>((uint64_t) want_ram, s_.resident_budget / one_place);
                }
                const uint64_t pool = pool_room();
                if (pool > usable) {
                    const uint64_t room = core::ram_tier_room(usable, plan_extra + tier_extra, true);
                    const int dev_homes = std::min(n_expert_, p.main_homes + p.peer_slots);
                    if (!p.any_per_expert || room < cold_ram_bytes(dev_homes)) {
                        const uint64_t places = room / one_place;
                        want_ram = std::min(want_ram, places ? (int) std::min<uint64_t>(places - 1, left) : 0);
                    }
                }
                const int carve = p.any_per_expert || reserve.per_off > 0
                    ? core::policy::unified_carve_homes_by_bytes(
                          pool, p.main_homes, [&](int h) { return homes_commit(p, h); }, one_place,
                          p.unified_gpu_reserve, plan_extra + tier_extra, want_ram, min_main)
                    : core::policy::unified_carve_homes(pool, p.main_homes, p.one_each, one_place,
                                                        p.unified_gpu_reserve, plan_extra + tier_extra, want_ram, min_main);
                p.main_homes -= carve;
            }
            ram_slots = ram_in();
            homes = core::policy::plan_homes(n_expert_, p.main_homes, p.peer_slots, ram_slots, ram_cap);
        }
    }
    unique_runway(homes);
    if (homes.file > 0 && p.any_per_expert && !peers_.empty() && p.peer_slots > p.uniform_peer_slots) {
        p.peer_slots = p.uniform_peer_slots;
        // fewer peer homes put other, hotter experts in RAM: with size classes their count depends on their sizes
        if (!ram_class_caps_.empty() && !direct_vram_ssd_) ram_slots = ram_in();
        homes = core::policy::plan_homes(n_expert_, p.main_homes, p.peer_slots, ram_slots, ram_cap);
        unique_runway(homes);
    }
    const bool use_compact_est = p.any_per_expert && homes.ram > 0 && homes.file == 0;
    const bool use_tiered_est = !ram_class_caps_.empty() && homes.ram > 0 && homes.file > 0;
    const uint64_t ram_extra = (homes.file == 0 && homes.main == 0 && homes.peer == 0) ? 0 : 1;
    // Shared canonical backing is charged once, by its owner only: the region already holds every expert,
    // and an attacher allocates no expert payload (charging it the private tier would misstate planned RAM).
    uint64_t est_ram_bytes =
        shared_held_ ? (shared_owner_ ? core::ram_padded(shared_region_bytes_) : 0)
        : homes.ram == 0 ? 0
        : use_compact_est ? ((homes.main + homes.peer) > 0 ? cold_ram_bytes(homes.main + homes.peer) : p.compact_ram_total)
        : use_tiered_est  ? tiered_ram_bytes_for(homes, base_counts_for(homes.main > 0 ? homes.main : p.copies, homes.main == 0))
                          : ((uint64_t) homes.ram + ram_extra) * ram_each(p, core::policy::place_slack(homes));
    est_ram_bytes += unique_swap_bytes(homes);
    homes_ = homes;
    p.avail_ram_room = core::ram_tier_room(ram_avail_for(usable, p.main_homes), plan_extra + tier_extra, true);
    p.swap_ram_room = s_.resident_budget > 0 ? std::min(p.avail_ram_room, s_.resident_budget) : p.avail_ram_room;
    const uint64_t planned_before = reads.planned_ram_bytes;
    reads.planned_ram_bytes += est_ram_bytes;
    if (reads.planned_ram_bytes > free_raw)
        basalt::log::warn("basalt generate",
                          "the expert tiers plan %lld MiB of RAM between them; %lld MiB is free - the load will run "
                          "past the free RAM and the guard will stop it (%lld MiB planned before this tier)",
                          (long long) (reads.planned_ram_bytes >> 20), (long long) (free_raw >> 20),
                          (long long) (planned_before >> 20));
    return finish_open(p, homes, ram_slots, ram_cap, avail, usable,
                       platform::effective_ram_reserve(hm, p.ram_reserve, true), tier_extra, est_ram_bytes, ram_given,
                       /*log_ram_floor=*/true, hm.commit_short(), reads, err);
}

bool ExpertTier::finish_open(OpenProbe& p, core::policy::Homes homes, int ram_slots, int ram_cap, uint64_t avail,
                             uint64_t usable, uint64_t eff_ram_reserve, uint64_t tier_extra, uint64_t est_ram_bytes,
                             bool ram_given, bool log_ram_floor, bool commit_short, core::LoadPlan& reads,
                             std::string& err) {
    homes_ = homes;
    const uint64_t plan_extra = core::plan_reserve(p.ram_reserve) - p.ram_reserve;
    // Pin tracking is charged on what this process registers (H2): a shared attacher allocates no payload
    // (est 0) but registers the whole region, so its charge is the padded region, not the estimate.
    uint64_t ram_floor = eff_ram_reserve + plan_extra + tier_extra +
                         (homes_.ram > 0 ? core::pin_tracking_bytes(shared_held_ ? core::ram_padded(shared_region_bytes_)
                                                                                 : est_ram_bytes) : 0);
    // the base arena (homes, or copies a long prompt borrows) leaves its reserve free; plan_ext() sizes what fills it
    // beside a short prompt
    reserve_ = p.reserve.beside_homes;
    if (s_.kv_floor_bytes > 0) {
        const uint64_t room = homes_.main > 0 ? floor_credit(p, homes_room(p, homes_.main)) : floor_credit(p, p.reserve.copies);
        if (s_.kv_floor_bytes > room)
            basalt::log::info(s_.area.c_str(), "the KV floor's %.0f MiB: %.0f MiB (one conversation at most) in the caches' room beside the "
                              "expert slots, the base placement is sized from %.0f MiB less for the rest", (double) s_.kv_floor_bytes / 1048576.0, (double) room / 1048576.0,
                              (double) (s_.kv_floor_bytes - room) / 1048576.0);
        else
            basalt::log::info(s_.area.c_str(), "the KV floor's %.0f MiB fit the caches' room beside the expert slots: the base placement is as without it",
                              (double) s_.kv_floor_bytes / 1048576.0);
    }
    modules_ = p.reserve.modules;
    per_layer_ = homes_.main > 0 ? homes_.main : p.copies;
    if (homes_.main == 0 && per_layer_ < s_.top_k) {
        if (cap_per_layer_ >= 0 && cap_per_layer_ < s_.top_k)
            err = s_.name + ": asks for " + std::to_string(cap_per_layer_) + " expert(s) per layer on the card, but a"
                  " token routes to " + std::to_string(s_.top_k) + " and each needs a card copy of its own, so the"
                  " floor is " + std::to_string(s_.top_k) + " (--expert-cache or --diag-tier-vram)";
        else
            err = s_.name + ": not enough device memory for the expert tier";
        return false;
    }
    if (!open_base(per_layer_, err)) return false;
    auto update_est_ram = [&](uint64_t next_est) {
        if (next_est == est_ram_bytes) return;
        const uint64_t was = est_ram_bytes;
        est_ram_bytes = next_est;
        reads.planned_ram_bytes = reads.planned_ram_bytes - std::min(reads.planned_ram_bytes, was) + est_ram_bytes;
        ram_floor = eff_ram_reserve + plan_extra + tier_extra +
                    (homes_.ram > 0 ? core::pin_tracking_bytes(est_ram_bytes) : 0);
    };
    if (p.any_per_expert && !peers_.empty() && homes_.file == 0) {
        // Refine compact peer homes against each layer's exact base_n(l) rank offset now that open_base() has settled it.
        int cur_peer = homes_.peer;
        int cur_ram = homes_.ram;
        for (int iter = 0; iter < 2; ++iter) {
            std::vector<int> off((size_t) n_layers_, 0);
            for (int l = 0; l < n_layers_; ++l)
                off[(size_t) l] = homes_.main > 0 ? homes_.main : std::min((int) base_n(l), cur_ram);
            const int exact_peer = std::min(peer_compact_count(p, off), n_expert_ - homes_.main);
            const int next_peer = std::max(0, exact_peer);
            const int next_ram = n_expert_ - homes_.main - next_peer;
            if (next_peer == cur_peer) break;
            cur_peer = next_peer;
            cur_ram = next_ram;
        }
        const uint64_t new_cold = (homes_.main + cur_peer) > 0 ? cold_ram_bytes(homes_.main + cur_peer) : p.compact_ram_total;
        const bool ram_fits =
            cur_ram == 0 ||
            (s_.diag_tier_ram >= 0
                 ? cur_ram <= s_.diag_tier_ram
                 : core::ram_tier_room(usable, plan_extra + tier_extra, true) >= new_cold &&
                       (s_.resident_budget == 0 || s_.resident_budget >= new_cold));
        if (ram_fits && cur_peer > 0) {
            peer_compact_ = true;
            homes_.peer = cur_peer;
            homes_.ram = cur_ram;
            update_est_ram(homes_.ram == 0 ? 0 : new_cold);
        } else {
            peer_compact_ = false;
            homes_.peer = std::min(homes_.peer, p.uniform_peer_slots);
            homes_.ram = std::min(ram_slots, n_expert_ - homes_.main - homes_.peer);
            homes_.file = n_expert_ - homes_.main - homes_.peer - homes_.ram;
            const bool compact_fb = homes_.ram > 0 && homes_.file == 0;
            const uint64_t ram_extra_fb = (homes_.file == 0 && homes_.main == 0 && homes_.peer == 0) ? 0 : 1;
            update_est_ram(homes_.ram == 0 ? 0
                           : compact_fb ? ((homes_.main + homes_.peer) > 0 ? cold_ram_bytes(homes_.main + homes_.peer) : p.compact_ram_total)
                                        : ((uint64_t) homes_.ram + ram_extra_fb) * ram_each(p, core::policy::place_slack(homes_)));
        }
    }
    if (!shared_held_ && homes_.ram > 0 && homes_.file > 0 && !ram_class_caps_.empty())
        update_est_ram(tiered_ram_bytes_for(homes_, base_counts_for(per_layer_, homes_.main == 0)) + unique_swap_bytes(homes_));
    if (split_.on() && split_.total() != homes_.peer) split_ = core::policy::split_trim(split_, homes_.peer);
    if (!peers_.empty()) peer_set_homes(homes_.peer);
    ram_places_ = 0;
    lead_on_ = false;
    ram_home_.clear();
    if (s_.lead_copies && homes_.main == 0 && !peers_.empty() && homes_.file == 0 && homes_.ram > 0 && ram_cap > homes_.ram) {
        // Copies-only beside a second card: the card's copy slots past the RAM head would stay empty (a copy is made from
        // RAM), so load_ram() also holds the hottest experts the second card homes, as many as the free RAM this start saw
        // has room for beside the tier's own (a busy machine takes fewer, never fails the start). Such a RAM tier is packed
        // at exact sizes, so the estimate is the bytes of the experts it holds, the same count the load makes.
        uint64_t own = 0;
        for (int l = 0; l < n_layers_; ++l)
            for (int r = 0; r < n_expert_; ++r)
                if (core::policy::place_of_rank(homes_, (int) base_n(l), r) == core::policy::Place::Ram)
                    own += blob_bytes_at(l, ranked(l, r));
        // ram_cap > homes_.ram implies a discrete (non-unified) tier, so ram_avail_for(usable, homes_.main) is usable.
        const uint64_t room = core::ram_tier_room(usable, plan_extra + tier_extra, true);
        const int cap = std::min(ram_cap, n_expert_);
        int most_base = 0;
        for (int l = 0; l < n_layers_; ++l) most_base = std::max(most_base, (int) base_n(l));
        const auto dup_bytes = [&](int places) {
            uint64_t sum = 0;
            for (int l = 0; l < n_layers_; ++l) {
                const int n = core::policy::lead_dup_in_layer((int) base_n(l), homes_.ram, homes_.peer, places);
                for (int r = homes_.ram; r < homes_.ram + n; ++r) sum += blob_bytes_at(l, ranked(l, r));
            }
            return sum;
        };
        const int want = std::min(cap, most_base);
        const int fit = core::policy::lead_places_fit(homes_.ram, want, room > own ? room - own : 0, dup_bytes);
        const uint64_t dup = dup_bytes(fit);
        if (fit > homes_.ram) {
            ram_places_ = fit;
            lead_on_ = true;
            const uint64_t was = est_ram_bytes;
            est_ram_bytes = own + dup;
            reads.planned_ram_bytes = reads.planned_ram_bytes - std::min(reads.planned_ram_bytes, was) + est_ram_bytes;
            ram_floor = eff_ram_reserve + plan_extra + tier_extra + core::pin_tracking_bytes(est_ram_bytes);
        }
        if (fit < want)
            basalt::log::warn(s_.area.c_str(), "the free RAM holds %d of the %d places a layer the card's copy slots would take from RAM (%.1f GiB held beside the tier's own, %.1f GiB of room): the slots past them stay empty",
                              fit, want, (double) dup / 1073741824.0, (double) room / 1073741824.0);
        else if (want > homes_.ram)
            basalt::log::info(s_.area.c_str(), "the card's copy slots fill from RAM for %d places a layer (%.1f GiB held in RAM beside the second card's homes)",
                              fit, (double) dup / 1073741824.0);
    }
    if (lead_on_) {   // the experts only RAM homes: a lend and a take-back favour their copies, whose loss sends them to the CPU
        ram_home_.assign((size_t) n_layers_ * n_expert_, 0);
        for (int l = 0; l < n_layers_; ++l)
            for (int r = 0; r < n_expert_; ++r)
                if (core::policy::place_of_rank(homes_, (int) base_n(l), r) == core::policy::Place::Ram)
                    ram_home_[(size_t) l * n_expert_ + (size_t) ranked(l, r)] = 1;
    }
    update_est_ram(plan_home_swaps(p.any_per_expert, est_ram_bytes, p.swap_ram_room));
    res_.assign((size_t) n_layers_ * n_expert_, -1);
    stamp_.assign((size_t) n_layers_ * n_expert_, 0);
    if (core::policy::look_half_life(s_.victim_half_life, homes_, frozen()) > 0) looks_.assign(stamp_.size(), 0);
    if (s_.learn_profile) profile_looks_.assign((size_t) n_layers_ * n_expert_, 0);
    owner_.assign((size_t) base_slots(), -1);
    busy_.assign((size_t) base_slots(), 0);
    int lo_prio = 0, hi_prio = 0;
    cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
    if (cudaEventCreateWithFlags(&fetch_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&gap_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&out_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithPriority(&fetch_stream_, cudaStreamNonBlocking, hi_prio) != cudaSuccess) {
        err = s_.name + ": cannot create the promotion stream";
        return false;
    }
    claim_cap_ = (int) kMaxPending;
    const size_t n_events = std::max(kEvents, (size_t) 2 * (size_t) std::max(s_.claims_per_row, 0) * kMaxWindow);
    for (size_t i = 0; i < n_events; ++i) {
        cudaEvent_t e, o;
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = s_.name + ": cannot create a promotion event";
            return false;
        }
        events_.push_back(e);
        if (cudaEventCreateWithFlags(&o, cudaEventDisableTiming) != cudaSuccess) {
            err = s_.name + ": cannot create a promotion event";
            return false;
        }
        out_events_.push_back(o);
        free_events_.push_back((int) i);
    }

    // the CPU side: the file view, the per-layer formats, the pool
    if (homes_.file > 0) {
        auto mf = s_.fd >= 0 ? platform::MappedFile::open_ro_fd(s_.fd, s_.path, &err)
                             : platform::MappedFile::open_ro(s_.path, &err);
        if (!mf) return false;
        file_ = std::move(*mf);
        platform::ram_guard_reclaim_view(file_.data(), file_.size());
    }
    auto uniform_scales = [&](int gu, int down) {
        if ((gu == GGML_TYPE_NVFP4) == (down == GGML_TYPE_NVFP4)) return true;
        err = "expert tier: prefill requires NVFP4 on all three projections or none";
        return false;
    };
    for (int l = 0; l < n_layers_; ++l) {
        const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
        if (!el.blob_bytes) {
            fmt_.push_back({});
            continue;
        }
        kernels::cpu::NativeFmt f;
        if (!uniform_scales(el.gu_type, el.d_type) ||
            !kernels::cpu::native_fmt(el.gu_type, el.d_type, s_.n_embd, s_.n_ff, f, err, el.clamp))
            return false;
        f.gate_softcap = el.gate_softcap;
        f.up_softcap = el.up_softcap;
        f.gelu = el.gelu;
        if (el.relu2 > 0) kernels::cpu::native_fmt_gateless(f, el.relu2);
        fmt_.push_back(f);
    }
    if (p.any_per_expert) {
        const auto& lay = kernels::cpu::expert_layout();
        fmt_at_.assign((size_t) n_layers_ * (size_t) n_expert_, {});
        for (int l = 0; l < n_layers_; ++l) {
            if (!has_per_expert(l)) continue;
            const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
            const bool from_spec = el.has_per_expert();
            for (int e = 0; e < n_expert_; ++e) {
                const int gu = from_spec ? el.expert_gu_type[(size_t) e] : lay.gu_type(l, e);
                const int dt = from_spec ? el.expert_d_type[(size_t) e] : lay.d_type(l, e);
                const int up = from_spec ? (el.expert_up_type.empty() ? gu : el.expert_up_type[(size_t) e])
                                         : lay.up_type(l, e);
                kernels::cpu::NativeFmt f;
                if (!uniform_scales(gu, dt) ||
                    !kernels::cpu::native_fmt(gu, dt, s_.n_embd, s_.n_ff, f, err, el.clamp, up)) return false;
                f.gate_softcap = el.gate_softcap;
                f.up_softcap = el.up_softcap;
                f.gelu = el.gelu;
                if (el.relu2 > 0) kernels::cpu::native_fmt_gateless(f, el.relu2);
                fmt_at_[(size_t) l * (size_t) n_expert_ + (size_t) e] = f;
            }
        }
    }
    act_stride_ = kernels::cpu::native_act_stride();
    for (const kernels::cpu::NativeFmt& f : fmt_) act_stride_ = std::max(act_stride_, f.act_bytes);
    for (const kernels::cpu::NativeFmt& f : fmt_at_) act_stride_ = std::max(act_stride_, f.act_bytes);
    act_stride_ = (act_stride_ + 63) / 64 * 64;
    act_ = (uint8_t*) platform::alloc_aligned(act_stride_ * kMaxRows, 64);
    const kernels::cpu::PoolAffinity affinity = s_.pool_affinity_given ? s_.pool_affinity : kernels::cpu::PoolAffinity::All;
    if (s_.shared_pool)
        pool_ = s_.shared_pool;
    else
        pool_ = std::make_shared<kernels::cpu::ExpertPool>(
            kernels::cpu::start_pool_workers(s_.pool_workers, s_.pool_affinity_given, affinity), affinity);

    if (!load_ram(reads, err)) return false;
    // Only on a card with memory of its own, where the cap leaves slots beside the homes. Without the staging the homes
    // serve alone.
    if (s_.copies_from_file && homes_.file > 0 && homes_.main > 0 && peers_.empty() && !p.unified && !direct_vram_ssd_ &&
        (cap_per_layer_ < 0 || homes_.main < cap_per_layer_)) {
        std::string why = "cannot pin the staging";
        if (!open_direct_staging(p.max_blob) || !fill_reads_.open(s_.path, s_.fd, why)) {
            close_direct_staging();
            basalt::log::warn(s_.area.c_str(), "the slots beside the homes are not filled from the file: %s", why.c_str());
        }
    }
    // Only spans committed synchronously are already deducted from free RAM when the next stage sizes its tier.
    const uint64_t deduct = std::min(est_ram_bytes, committed_ram());
    reads.planned_ram_bytes = reads.planned_ram_bytes > deduct ? reads.planned_ram_bytes - deduct : 0;
    if (homes_.file > 0 && (cover_ > 0 || direct_vram_ssd_)) {
        platform::HostMemory now;
        const uint64_t free = platform::host_available_memory(now) ? platform::ram_usable(now.physical(), p.ram_reserve, false) : 0;
        const uint64_t cache_room = free > reads.planned_ram_bytes ? free - reads.planned_ram_bytes : 0;
        const uint64_t spilled = spill().bytes / (uint64_t) n_layers_ * (uint64_t) std::max(n_layers_, s_.profile_layers);
        const platform::FileCache cache =
            core::policy::refill_cache(ram_given, split_stage() || !peers_.empty(), spilled, cache_room);
        prompt_cache_ = cache == platform::FileCache::Use ? platform::FileCache::BypassOnLinux : cache;
        const platform::ReadScheduling scheduling = s_.inline_file_reads ? platform::ReadScheduling::InlineOnPhysical
                                                                          : platform::ReadScheduling::Automatic;
        if (!reads_.open(s_.path, s_.fd, err, cache, scheduling)) return false;
        if (!direct_vram_ssd_ &&
            core::policy::spill_uses_promote_gate(true, s_.admit_uses, s_.victim_half_life, s_.admit_margin, split_stage()))
            uses_.assign((size_t) n_layers_ * n_expert_, 0);
        // Where RAM keeps the whole file cached (land_ram), the pool computes a file expert straight from the mapping: a visit
        // would only read it again.
        visit_reads_ = s_.visit_reads && peers_.empty() && !p.unified &&
                       !should_keep_page_cache(s_.range.size(), est_ram_bytes - deduct);
        if (visit_reads_) {
            visited_.assign((size_t) n_layers_ * n_expert_, 0);
            from_file_.assign((size_t) n_layers_ * n_expert_, 0);
        }
    }
    if (s_.admit_uses > 0) uses_.assign((size_t) n_layers_ * n_expert_, 0);
    if (!s_.shared_pool) {
        uint64_t resident_bytes = 0;
        for (int l = 0; l < n_layers_; ++l) resident_bytes += held_bytes(l);
        std::printf("auto flags: resident %.1f GB, pool-workers %d\n",
                    (double) resident_bytes / 1e9, pool_->workers());
        std::fflush(stdout);
    }
    if (log_ram_floor) {   // "free" is then the free commit charge, which bounds the reading
        if (!shared_held_ && !direct_vram_ssd_ &&
            core::policy::resident_budget_limited_by_ram(s_.resident_budget, p.avail_ram_room, homes_.file,
                                                         s_.diag_tier_ram >= 0))
            basalt::log::warn(s_.area.c_str(),
                              "--resident-budget-gib %.2f: limiting the RAM expert tier to %.1f GiB "
                              "to leave the RAM floor free",
                              (double) s_.resident_budget / 1073741824.0, (double) p.avail_ram_room / 1073741824.0);
        basalt::log::info("basalt generate", "RAM floor %.1f GiB of %.1f GiB free%s%s", (double) ram_floor / 1073741824.0,
                          (double) avail / 1073741824.0, commit_short ? " commit charge" : "",
                          commit_short ? (platform::commit_headroom_note() + "; a larger page file raises it").c_str() : "");
    }
    for (size_t c = 0; c < peers_.size(); ++c) {   // one card: the single second card's line; several: each with its block of layers
        const int nl = blocks_.hi[c] - blocks_.lo[c];
        if (split_.on())
            basalt::log::info(s_.area.c_str(), "peer GPU %d: %lld experts (%d in each of %d layers)", peers_[c]->device(),
                              (long long) split_.per[c] * n_layers_, split_.per[c], n_layers_);
        else if (peers_.size() == 1)
            basalt::log::info(s_.area.c_str(), "peer GPU %d: %lld experts", peers_[c]->device(), (long long) nl * homes_.peer);
        else
            basalt::log::info(s_.area.c_str(), "peer GPU %d: %lld experts (layers %d-%d)", peers_[c]->device(),
                              (long long) nl * homes_.peer, blocks_.lo[c], blocks_.hi[c] - 1);
    }
    // Copies only on one card with every expert in RAM: a second card already computes the experts a copy would serve.
    if (platform::HostMemory now; homes_.file == 0 && fmt_at_.empty() && !p.unified && peers_.empty() && s_.profile_layers <= 0 && !s_.shared_pool &&
                                  platform::host_available_memory(now)) {
        const uint64_t keep = plan_extra + reads.planned_ram_bytes, room = platform::ram_usable(now.physical(), p.ram_reserve, false);
        ready_ = room > keep ? ReadyExperts::create(fmt_, n_expert_, room - keep, *pool_) : nullptr;
        if (ready_)
            basalt::log::info(s_.area.c_str(), "ready experts: %d of %d a layer as bit planes for the CPU, %.1f GiB of RAM",
                              ready_->per_layer(), n_expert_, (double) ready_->bytes() / (double) (1ull << 30));
    }
    basalt::log::info(s_.area.c_str(), "expert homes of %d per layer: main card %d, second card %d, RAM %d, file %d; main card copies %lld "
                 "(%.0f MiB free as the tier opened)",
                 n_expert_, homes_.main, homes_.peer, homes_.ram, homes_.file, (long long) (per_layer_ + ext_per_layer_ - homes_.main),
                 (double) p.free_b / 1048576.0);
    if (uses_unique_homes())
        basalt::log::info(s_.area.c_str(), "expert tier: unique expert homes, no main-card copy slots");
    program::warn_spill(spill(), peers_.empty() ? ", or --gpu 0,1 --gpu-mode peer" : "");
    basalt::log::info(s_.area.c_str(), "VRAM expert tier %.2f GiB, %lld of %d experts per layer (%.0f%%); CPU pool %d workers",
                 cache_.gib(), (long long) per_layer_, n_expert_, 100.0 * (double) per_layer_ / n_expert_, pool_->workers());
    if (direct_vram_ssd_)
        basalt::log::info(s_.area.c_str(), "VRAM direct file tier: %d staging slots (%.0f MiB, %s)",
                          kStageSlots, (double) stage_bytes_ / 1048576.0,
                          stage_mapped_ > 0 ? "host VMM" : "mapped host");
    bool uniform = true;
    for (int l = 0; l < n_layers_; ++l) uniform = uniform && base_n(l) == per_layer_;
    if (!uniform) {
        std::string by;
        for (int l = 0; l < n_layers_; ++l) by += (l ? " " : "") + std::to_string(base_n(l));
        basalt::log::info(s_.area.c_str(), "VRAM expert tier copies by layer (the model's weights): %s", by.c_str());
    }
    if (homes_.file == 0 && s_.host.ram_only) s_.host.ram_only();
    return true;
}

int ExpertTier::peer_take(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                          int tokens, double pre_route_cycles, double main_macs, bool add_return) const {
    if (rates_.empty()) return 0;
    const prefill::ShareRates r = prefill::main_kernel_rates(rates_[(size_t) layer], main_macs);
    const double lead = r.sm_hz0 > 0 ? (double) tokens * pre_route_cycles / r.sm_hz0 : 0;
    const double in_row = (double) (prefill::mmq::q8_bytes(2, s_.n_embd) - prefill::mmq::q8_bytes(1, s_.n_embd));
    const double out_row = 4.0 * (double) s_.n_embd;
    const double act_bytes = tokens > 0 ? (double) tokens * in_row : -1.0;
    const prefill::PeerShare* sh = share_for(layer);
    const double out_cap = (tokens > 0 && sh && sh->can_reduce(tokens)) ? (double) tokens * out_row : -1.0;
    const double blob = (double) s_.layers[(size_t) layer].blob_bytes;
    const double cap_s = (sh && r.link1 > 0) ? (double) sh->stage_capacity(tokens) * blob / r.link1 : 0.0;
    const double peer_lead = (lead > 0.0 && cap_s > 0.0) ? std::min(lead, cap_s) : 0.0;
    return prefill::peer_take(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, lead, -1.0,
                              act_bytes, out_cap, peer_lead, add_return);
}

void ExpertTier::release_peer_reduce() {
    for (auto& sh : shares_)
        if (sh) sh->release_reduce();
}

// Second card `card`'s prompt share takes its buffers before the card's slots are sized, and the prices of its layers.
bool ExpertTier::open_share(size_t card, std::string& err) {
    // A model that states no prompt chunk has no prompt share: the peer holds and computes experts, and the model's own
    // prompt path reads them the way it reads the rest, so no staging goes on that card.
    if (!s_.share_max_tokens) return true;
    // EXL3/STQ packs use their own prompt path instead of MMQ PeerShare; skip staging so the peer keeps all VRAM for slots.
    auto is_exl3_or_stq = [](int t) { return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t); };
    const auto& lay = kernels::cpu::expert_layout();
    for (int l = 0; l < n_layers_; ++l) {
        const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
        if (is_exl3_or_stq(el.gu_type) || is_exl3_or_stq(el.d_type)) return true;
        for (int t : el.expert_gu_type)
            if (is_exl3_or_stq(t)) return true;
        for (int t : el.expert_d_type)
            if (is_exl3_or_stq(t)) return true;
        if (!lay.expert_bytes.empty() && lay.n_layers == n_layers_ && lay.has_per_expert(l)) {
            for (int t : lay.expert_gu_type[(size_t) l])
                if (is_exl3_or_stq(t)) return true;
            for (int t : lay.expert_d_type[(size_t) l])
                if (is_exl3_or_stq(t)) return true;
        }
    }
    prefill::PeerShare::Dims d;
    d.n_embd = s_.n_embd;
    d.n_ff = s_.n_ff;
    d.group_bytes = (size_t) s_.share_stride * (size_t) d.launch_experts;
    d.act_bytes = prefill::mmq::q8_bytes(s_.share_max_tokens, s_.n_embd);
    d.max_tokens = s_.share_max_tokens;
    d.max_rows = (int64_t) s_.share_max_tokens * s_.top_k;
    d.n_expert = n_expert_;
    d.peer_reserve_bytes = (size_t) ((uint64_t) std::max(s_.peer_reserve_for(card), 0) << 20);
    int main_dev = 0;
    cudaGetDevice(&main_dev);
    // the share runs on the card that holds the block's homes: start_peer hands it device pointers into that card's slots
    const int dev = peers_[card]->device();
    auto share = std::make_unique<prefill::PeerShare>();
    if (!share->open(main_dev, dev, d, err)) return false;
    shares_.push_back(std::move(share));
    return true;
}

std::vector<ExpertTier::CardSlots> ExpertTier::slots_by_card() const {
    int dev = device_;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const uint64_t mapped = (uint64_t) (cache_.mapped_bytes() + ext_.mapped_bytes());
    const uint64_t lent = lent_bytes_ + ext_lent_bytes_;
    std::vector<CardSlots> out{{dev, slots(), mapped > lent ? mapped - lent : 0}};
    for (const auto& p : peers_)
        if (p) out.push_back({p->device(), p->cache().slots(), (uint64_t) p->cache().mapped_bytes()});
    return out;
}

uint64_t ExpertTier::ram_bytes() const {
    if (ram_.empty() || cover_ <= 0) return 0;
    uint64_t n = 0;
    for (int l = 0; l < n_layers_; ++l) n += ram_span(l);
    return n;
}

int64_t ExpertTier::gpu_slots() const {
    int64_t n = slots();
    for (const auto& p : peers_)
        if (p) n += p->cache().slots();
    return n;
}

void ExpertTier::expert_pairs(std::vector<uint8_t>& pair_home, std::vector<uint32_t>& lookups) {
    if (!map_.is_open()) map_.open(n_layers_, n_expert_);
    pair_home.clear();
    for (int l = 0; l < n_layers_; ++l)
        for (int e = 0; e < n_expert_; ++e) {
            const Source s = locate(l, e);
            pair_home.push_back((uint8_t) (s.dev ? ExpertHome::Vram : s.peer ? ExpertHome::Peer : s.pinned ? ExpertHome::Ram : ExpertHome::File));
        }
    map_.take(lookups);
}

program::ExpertSpill ExpertTier::spill() const {
    uint64_t bytes = 0;
    if (homes_.file > 0 && any_per_expert()) {
        for (int l = 0; l < n_layers_; ++l) {
            const int copies = homes_.main > 0 || base_lo_.empty() ? 0 : (int) base_n(l);
            for (int r = 0; r < n_expert_; ++r)
                if (core::policy::place_of_rank(homes_, copies, r) == core::policy::Place::File) bytes += blob_bytes_at(l, ranked(l, r));
        }
    } else {
        for (const ExpertTierSpec::Layer& e : s_.layers) bytes += e.blob_bytes * (uint64_t) homes_.file;
    }
    return {(int64_t) n_layers_ * homes_.file, (int64_t) n_layers_ * n_expert_, bytes};
}

}  // namespace basalt::core
