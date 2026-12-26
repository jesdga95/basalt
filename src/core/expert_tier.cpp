// src/core/expert_tier.cpp - the routed-expert tiers.
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/exact_slots.hpp"
#include "basalt/core/gpu_mem_info.hpp"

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
#include <cmath>
#include <chrono>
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

ExpertTier::ExpertTier(ExpertTierSpec spec) : s_(std::move(spec)) {}

ExpertTier::~ExpertTier() {
    drain_direct_pending();
    std::string read_err;
    await_reads(read_err);   // the reads write into the RAM tier or staging ring freed below
    wait_stage_all();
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
    if (gap_ev_) cudaEventDestroy(gap_ev_);
    if (copy_stream_) cudaStreamDestroy(copy_stream_);
    if (out_stream_) cudaStreamDestroy(out_stream_);
    if (fetch_stream_) cudaStreamDestroy(fetch_stream_);
    for (size_t l = 0; l < ram_.size(); ++l) {
        if (ram_[l] == nullptr) continue;
        if (l < ram_pins_.size()) core::unpin_ram(ram_[l], ram_pins_[l]);
    }
    ram_allocations_.clear();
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

bool ExpertTier::open(const Reserve& reserve, float* h_rows, core::LoadPlan& reads, std::string& err) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = s_.gpus.cards.empty() ? 0 : s_.gpus.cards[0].device;
    device_ = dev;
    n_layers_ = s_.n_layers;
    n_expert_ = s_.n_expert;
    uint64_t one_each = 0, one_each_ram = 0, max_blob = 0;   // bytes of one slot in every layer, of one RAM place in every layer
    bool any_per_expert = false;
    uint64_t compact_ram_total = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const ExpertTierSpec::Layer& e = s_.layers[(size_t) l];
        const uint64_t aligned = (e.blob_bytes + 255) / 256 * 256;
        one_each += aligned;
        one_each_ram += e.blob_bytes;
        max_blob = std::max(max_blob, aligned);
        any_per_expert = any_per_expert || has_per_expert(l);
        compact_ram_total += layer_bytes(l);
    }
    fetch_scratch_max_blob_ = max_blob;
    // On platforms with bounded host registration, hold a temporary VRAM guard matching fetch_scratch across
    // open_base()/load_ram() so large host VMM mappings do not starve peer/split device allocations, then release it
    // before attach()/open_fetch_scratch().
    void* early_vram_guard = nullptr;
    if constexpr (platform::kBoundHostRegistration) {
        if (s_.fetch_scratch > 0 && max_blob > 0) {
            if (cudaMalloc(&early_vram_guard, (size_t) s_.fetch_scratch * (size_t) max_blob) != cudaSuccess) {
                (void) cudaGetLastError();
                early_vram_guard = nullptr;
            }
        }
    }
    struct EarlyGuardRelease {
        void*& p;
        ~EarlyGuardRelease() { if (p) { cudaFree(p); p = nullptr; } }
    } early_guard_release{early_vram_guard};
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    one_each_ = one_each;
    auto slots_in = [&](uint64_t room, uint64_t left_free) { return (int) core::policy::slots_beside(room, left_free, one_each, n_expert_); };
    if (!load_rank(err)) return false;
    const bool unified = core::current_device_unified_memory();
    const uint64_t ram_reserve = platform::ram_reserve();
    const uint64_t plan_extra = core::plan_reserve(ram_reserve) - ram_reserve;
    uint64_t eff_ram_reserve = ram_reserve;
    if (unified) {
        platform::HostMemory hm0;
        if (platform::host_available_memory(hm0))
            eff_ram_reserve = platform::effective_ram_reserve(hm0, ram_reserve, true);
    }
    const uint64_t asked_free = (uint64_t) s_.vram_reserve_mib << 20;
    const uint64_t vram_floor = unified ? std::max(asked_free, eff_ram_reserve) : asked_free;
    auto copies_in = [&](uint64_t room) {
        int n = slots_in(room, reserve.copies + vram_floor);
        if (any_per_expert)
            n = (int) std::max<int64_t>(n, fit_tiered_slots(room, reserve.copies, vram_floor, n_expert_));
        return n;
    };
    // what the homes leave free: `reserve.homes` and the staging of each expert a layer leaves off the card
    auto homes_room = [&](int homes) { return reserve.homes + (uint64_t) std::max(n_expert_ - homes, 0) * reserve.per_off; };
    auto main_homes_in = [&](uint64_t room) {
        int n = (int) core::policy::homes_beside(room, reserve.homes + vram_floor, one_each, reserve.per_off, n_expert_);
        if (any_per_expert)   // (sized for the staging of every expert: a tiered home's bytes vary)
            n = (int) std::max<int64_t>(
                n, fit_tiered_slots(room, homes_room(0), vram_floor, n_expert_, /*allow_weighted=*/false));
        return n;
    };
    auto main_homes_bytes = [&](int homes) -> uint64_t {
        if (homes <= 0) return 0;
        return any_per_expert ? tiered_base_bytes(homes, /*allow_weighted=*/false) : (uint64_t) homes * one_each;
    };
    // a held KV floor counts free up to the caches' room each arrangement leaves (kv_floor_bytes)
    const auto floor_credit = [&](uint64_t beside) {
        return core::policy::kv_floor_credit(s_.kv_floor_bytes, s_.kv_floor_one_conv, reserve.caches, beside, reserve.modules);
    };
    int copies = copies_in(free_b + floor_credit(reserve.copies));
    int main_homes = main_homes_in(free_b + floor_credit(reserve.homes));
    start_floor_ = free_floor_ = vram_floor;
    if (s_.expert_cache > 0) {
        cap_per_layer_ = s_.expert_cache / n_layers_;
        exact_per_layer_ = std::min<int64_t>(cap_per_layer_, n_expert_);   // honoured or refused (plan_ext), never trimmed
    }
    if (s_.diag_tier_vram >= 0) cap_per_layer_ = cap_per_layer_ >= 0 ? std::min<int64_t>(cap_per_layer_, s_.diag_tier_vram) : s_.diag_tier_vram;
    if (cap_per_layer_ >= 0) {
        copies = (int) std::min<int64_t>(copies, cap_per_layer_);
        main_homes = (int) std::min<int64_t>(main_homes, cap_per_layer_);
    }
    // Decode-rate guard: main homes above are sized by VRAM room alone, which
    // on unified memory leaves the split to chance. Measure each card's
    // decode-shape expert streaming rate (M=16, weight-bound) and, only when
    // a peer streams faster than the main card, cap main homes to its rate
    // share of the experts. A slower peer (Thor's iGPU vs the RTX) leaves
    // main homes at the VRAM maximum, as measured tg A/Bs require.
    if (s_.n_embd > 0 && s_.n_ff > 0 && s_.gpus.cards.size() > 1) {
        int main_dev = 0;
        if (cudaGetDevice(&main_dev) == cudaSuccess) {
            decode_rate_main_ = core::calibrate_decode_expert_rate(main_dev, s_.n_embd, s_.n_ff);
            decode_rate_peer_.clear();
            double peer_rate = 0.0;
            for (size_t c = 1; c < s_.gpus.cards.size(); ++c) {
                const double r = core::calibrate_decode_expert_rate(s_.gpus.cards[c].device, s_.n_embd, s_.n_ff);
                decode_rate_peer_.push_back(r);
                peer_rate = std::max(peer_rate, r);
            }
            basalt::log::info(s_.area.c_str(),
                              "decode calibration: main %.0f GB/s, fastest peer %.0f GB/s (main homes %d)",
                              decode_rate_main_ / 1e9, peer_rate / 1e9, main_homes);
            if (decode_rate_main_ > 0.0 && peer_rate > decode_rate_main_) {
                const double share = decode_rate_main_ / (decode_rate_main_ + peer_rate);
                const int target = (int) std::max<int64_t>(s_.top_k, std::llround(share * (double) n_expert_));
                if (target < main_homes) {
                    basalt::log::info(s_.area.c_str(),
                                      "decode calibration: peer streams faster (%.0f vs %.0f GB/s); main homes %d -> %d",
                                      peer_rate / 1e9, decode_rate_main_ / 1e9, main_homes, target);
                    main_homes = target;
                }
            }
        }
    }

    // The second cards (model::PeerHooks): each owns a block of layers and holds that block's second-card homes, so every
    // layer has one. They open here, before the prompt buffers and the RAM reading below, so the RAM tier sees their host
    // buffers; a card that would hold nothing is refused there, not left idle.
    layer_card_.assign((size_t) n_layers_, 0);
    peer_rows_ = h_rows;
    main_homes_ = main_homes;
    peer_compact_ = false;
    peer_init_room_.clear();
    if (!peer_open(s_.gpus, err)) return false;
    for (const auto& p : peers_) peer_init_room_.push_back(p->room());
    const int uniform_peer_slots = peers_.empty() ? 0 : split_.on() ? split_.total() : peer_placement().homes;
    std::vector<std::vector<uint64_t>> ranked_bytes;
    auto peer_compact_count = [&](const std::vector<int>& rank_offset) -> int {
        if (!any_per_expert || peers_.empty()) return 0;
        if (ranked_bytes.empty()) {
            ranked_bytes.resize((size_t) n_layers_);
            for (int l = 0; l < n_layers_; ++l) {
                ranked_bytes[(size_t) l].resize((size_t) n_expert_);
                for (int r = 0; r < n_expert_; ++r)
                    ranked_bytes[(size_t) l][(size_t) r] = blob_bytes_at(l, ranked(l, r));
            }
        }
        std::vector<uint64_t> eff_room = peer_init_room_;
        if (!s_.gpus.given.empty() && eff_room.size() > 1) {
            const std::vector<double> sh = model::peer_shares(s_.gpus, model::ShareUse::Experts);
            if (sh.size() == eff_room.size()) {
                uint64_t all = 0;
                for (uint64_t r : eff_room) all += r;
                for (size_t c = 0; c < eff_room.size(); ++c)
                    eff_room[c] = std::min<uint64_t>(eff_room[c], (uint64_t) (sh[c] * (double) all));
            }
        }
        const uint64_t fetch_need = (uint64_t) core::policy::kPeerFetchSlots * max_blob;
        std::vector<uint64_t> base_res(eff_room.size(), 0);
        std::vector<uint64_t> fetch_res(eff_room.size(), 0);
        for (size_t c = 0; c < eff_room.size(); ++c) {
            base_res[c] = ((uint64_t) std::max(s_.peer_reserve_for(c), 0) << 20) + peer_prefill_keep(peer_init_room_[c]);
            fetch_res[c] = base_res[c] + fetch_need;
        }
        int n = core::policy::compact_peer_slots(blocks_, ranked_bytes, rank_offset, eff_room, fetch_res, n_expert_);
        if (n <= 0) n = core::policy::compact_peer_slots(blocks_, ranked_bytes, rank_offset, eff_room, base_res, n_expert_);
        return n;
    };
    int peer_slots = uniform_peer_slots;
    if (any_per_expert && !peers_.empty()) {
        const int est_off = std::min(n_expert_, s_.keep_homes ? main_homes : copies);
        peer_slots = std::max(uniform_peer_slots, peer_compact_count(std::vector<int>((size_t) n_layers_, est_off)));
    }

    // The prompt and image buffers first, so the free memory the tier reads already lacks them. The ring of file reads
    // comes only when experts may stay in the file.
    platform::HostMemory hm;
    uint64_t free_raw = 0, avail = 0;
    uint64_t usable_phys = 0;   // the same usable RAM without the commit bound (the OS file cache takes no commit charge)
    // A split tier's sibling plans before this one and its spans commit only when the load reads them, so the OS still
    // shows the RAM they will take: the free RAM a tier sizes itself against is less what the tiers before this one
    // planned (0 for the first tier, so a single tier's own reading is unchanged).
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
    // the image encoder's cuBLAS handle takes host memory when created, so it is taken before the reading
    if (s_.host.open && !s_.host.open(err)) return false;
    host_bytes_ = s_.host.bytes ? s_.host.bytes() : 0;
    uint64_t usable = read_usable();
    if (unified && s_.host.open && core::device_memory(-1, free_b, total_b, why)) {
        main_homes = std::min(main_homes, main_homes_in(free_b));
        copies = std::min(copies, copies_in(free_b));
        if (cap_per_layer_ >= 0) {
            main_homes = (int) std::min<int64_t>(main_homes, cap_per_layer_);
            copies = (int) std::min<int64_t>(copies, cap_per_layer_);
        }
    }
    // On a unified-memory GPU, GPU allocations and host RAM can draw from one
    // physical pool: main_homes is not allocated yet, so subtract its planned bytes and full-context prompt reserve
    // before sizing the RAM tier, and keep homes on the GPU rather than duplicating every expert into copies-only.
    // Subtract only the excess of vram_floor over the effective RAM reserve here since `usable` already deducts it.
    // The homes' bytes count the staging of the experts they leave off the card, so a count that falls later (the file
    // ring, the carve) adds the staging it moves off.
    auto homes_commit = [&](int homes) { return main_homes_bytes(homes) + homes_room(homes) - reserve.homes; };
    const uint64_t unified_gpu_reserve =
        reserve.homes + (unified && vram_floor > eff_ram_reserve ? vram_floor - eff_ram_reserve : 0);
    // Only device homes may use the dedicated part of a shared pool. Keep the host tier inside its own
    // usable budget, which already accounts for the effective RAM reserve and earlier split tiers.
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
        return free > eff_ram_reserve ? free - eff_ram_reserve : 0;
    };
    auto ram_avail_for = [&](uint64_t host_usable, int homes) -> uint64_t {
        if (!unified) return host_usable;
        return std::min(host_usable, core::policy::unified_ram_available_bytes(pool_room(), homes_commit(homes),
                                                                              unified_gpu_reserve));
    };
    // places per layer above the reserve, less the spare each layer keeps, in `bytes` of usable RAM.
    // For v8 per-expert layers:
    //  - if ALL n_expert_ experts fit compactly (exact sizes, no swap spare needed), report n_expert_;
    //  - otherwise, if GPU homes take the hottest `dev_homes` experts and the remaining cold experts fit
    //    compactly in RAM, report `n_expert_ - dev_homes` so
    //    plan_homes assigns zero file spill while keeping GPU homes pinned in place.
    auto cold_ram_bytes = [&](int homed) -> uint64_t {
        uint64_t sum = 0;
        for (int l = 0; l < n_layers_; ++l) {
            if (has_per_expert(l)) {
                for (int r = homed; r < n_expert_; ++r) sum += blob_bytes_at(l, ranked(l, r));
            } else {
                sum += (uint64_t) std::max(0, n_expert_ - homed) * s_.layers[(size_t) l].blob_bytes;
            }
        }
        return sum;
    };
    auto places_in = [&](uint64_t bytes, int dev_homes, uint64_t cold_ram_total) {
        const uint64_t room = core::ram_tier_room(bytes, plan_extra + tier_extra, true);
        if (any_per_expert && room >= compact_ram_total) return (uint64_t) n_expert_;
        if (any_per_expert && dev_homes > 0 && room >= cold_ram_total)
            return (uint64_t) (n_expert_ - dev_homes);
        const uint64_t places = room / one_each_ram;
        return places > 0 ? places - 1 : 0;
    };
    const bool ram_given = s_.resident_budget > 0 || s_.diag_tier_ram >= 0;
    auto ram_in = [&] {
        const int dev_homes = std::min(n_expert_, main_homes + peer_slots);
        const uint64_t cold_ram_total = (any_per_expert && dev_homes > 0) ? cold_ram_bytes(dev_homes) : 0;
        const uint64_t ram_avail = ram_avail_for(usable, main_homes);
        int slots = (int) std::min<uint64_t>(places_in(ram_avail, dev_homes, cold_ram_total), (uint64_t) n_expert_);
        if (s_.resident_budget > 0) {
            uint64_t b_slots = s_.resident_budget / one_each_ram;
            if (any_per_expert && s_.resident_budget >= compact_ram_total) b_slots = (uint64_t) n_expert_;
            else if (any_per_expert && dev_homes > 0 && s_.resident_budget >= cold_ram_total)
                b_slots = std::max(b_slots, (uint64_t) (n_expert_ - dev_homes));
            slots = std::min(slots, (int) std::min<uint64_t>(b_slots, (uint64_t) n_expert_));
        }
        if (s_.diag_tier_ram >= 0) slots = std::min(s_.diag_tier_ram, n_expert_);
        return slots;
    };
    int ram_slots = ram_in();
    // what the machine can give the tier whatever else runs: its RAM (or the container's) less the engine's own buffers.
    // The home-versus-copies choice reads this alone, so the cache state at start never moves it.
    const uint64_t phys = platform::total_physical_memory();
    const platform::HostMemory total_hm = hm.capacity(phys);
    // In --gpu-mode split each card's tier holds only n_layers_ of s_.profile_layers MoE layers, so one_each_ram is
    // that slice's size; share the machine's whole expert RAM room proportionally across the slices so split tiers do
    // not each claim the whole host RAM and falsely switch from VRAM homes to copies-only.
    const uint64_t whole_room = core::ram_tier_room(total_hm, ram_reserve, true, host_bytes_ + plan_extra);
    const uint64_t slice_room = core::policy::split_ram_share(whole_room, n_layers_, s_.profile_layers);
    const int eff_main = std::min(main_homes, std::max(0, n_expert_ - std::min(peer_slots, n_expert_)));
    const uint64_t cap_places =
        any_per_expert
            ? core::policy::v8_cap_places(n_expert_, main_homes, peer_slots, slice_room, compact_ram_total,
                                          one_each_ram, main_homes_bytes(eff_main))
            : slice_room / one_each_ram;
    // Keep GPU homes on unified memory unless a diagnostic requests a specific RAM tier.
    const int ram_cap = s_.keep_homes ? 0
                        : s_.diag_tier_ram >= 0 ? -1
                        : unified ? 0
                        : ram_given ? -1
                        : (int) std::min<uint64_t>(cap_places > 0 ? cap_places - 1 : 0, 1u << 20);
    homes_ = core::policy::plan_homes(n_expert_, main_homes, peer_slots, ram_slots, ram_cap);
    if (homes_.file > 0) {   // experts stay in the file: the ring of its reads takes RAM before the tier is sized
        if (s_.host.set_ring && !s_.host.set_ring(s_.ring_pieces, err)) return false;
        usable = read_usable();
        if (unified && core::device_memory(-1, free_b, total_b, why)) {
            main_homes = std::min(main_homes, main_homes_in(free_b));
            if (cap_per_layer_ >= 0) main_homes = (int) std::min<int64_t>(main_homes, cap_per_layer_);
        }
        // and they read through the OS file cache, which keeps its floor beside the reserve (the ring holds a prompt's
        // reads, so only the layers count)
        core::FileCache cache;
        for (const auto& e : s_.layers) cache.layer_bytes = std::max<uint64_t>(cache.layer_bytes, (uint64_t) n_expert_ * e.blob_bytes);
        // A resident budget caps the RAM tier, but need not leave enough room for the cache.
        if (s_.diag_tier_ram < 0 && (!unified || !ram_given)) {
            const uint64_t ram_avail = ram_avail_for(usable, main_homes);
            const uint64_t keep = core::pinned_cache_keep(
                core::file_cache_keep(ram_avail, ram_avail_for(usable_phys, main_homes), plan_extra, true,
                                      (uint64_t) (homes_.ram + homes_.file + 1) * one_each_ram, cache),
                hm.available - hm.pinnable);
            // On unified memory, what the homes leave free is already free in the same pool for prompts/page cache; only
            // keep any file-cache requirement beyond it.
            const uint64_t beside = homes_room(main_homes);
            tier_extra = unified ? (keep > beside ? keep - beside : 0) : keep;
        }
        // On unified memory, when experts spill to the file and the caller fetches misses through fetch()/await_fetch()
        // (!keep_homes) without an explicit RAM tier cap, stream file misses through a small shared device-accessible
        // host staging ring directly into permanent VRAM slots rather than carving a per-layer RAM LRU from main_homes.
        const bool want_direct_ssd = unified && !s_.keep_homes && s_.diag_tier_ram <= 0 && max_blob > 0 &&
                                     (homes_.ram == 0 || (cap_per_layer_ < 0 && s_.resident_budget == 0));
        if (want_direct_ssd && open_direct_staging(max_blob)) {
            direct_vram_ssd_ = true;
            if (core::device_memory(-1, free_b, total_b, why)) {
                main_homes = std::min(main_homes, main_homes_in(free_b));
                if (cap_per_layer_ >= 0) main_homes = (int) std::min<int64_t>(main_homes, cap_per_layer_);
            }
            ram_slots = 0;
            homes_ = core::policy::plan_homes(n_expert_, main_homes, peer_slots, /*ram_slots=*/0, ram_cap);
            if (homes_.file == 0) {
                direct_vram_ssd_ = false;
                close_direct_staging();
            }
        } else {
            // Fall back to carving a small pinned RAM LRU cache from main_homes (e.g., keep_homes callers or explicit
            // --diag-tier-ram > 0) so async reads and VRAM promotion stay active.
            if (unified && s_.diag_tier_ram != 0) {
                const int left = n_expert_ - std::min(peer_slots, n_expert_);
                const int min_main = std::max(s_.top_k, 1);
                int want_ram = 0;
                if (s_.diag_tier_ram > 0) {
                    want_ram = std::min(left, s_.diag_tier_ram);
                } else {
                    want_ram = core::policy::unified_file_cache_slots(n_expert_, main_homes, peer_slots, s_.top_k);
                    if (s_.resident_budget > 0)
                        want_ram = (int) std::min<uint64_t>((uint64_t) want_ram, s_.resident_budget / one_each_ram);
                }
                const uint64_t pool = pool_room();
                if (pool > usable) {
                    const uint64_t room = core::ram_tier_room(usable, plan_extra + tier_extra, true);
                    const int dev_homes = std::min(n_expert_, main_homes + peer_slots);
                    if (!any_per_expert || room < cold_ram_bytes(dev_homes)) {
                        const uint64_t places = room / one_each_ram;
                        want_ram = std::min(want_ram, places ? (int) std::min<uint64_t>(places - 1, left) : 0);
                    }
                }
                const int carve = any_per_expert || reserve.per_off > 0
                    ? core::policy::unified_carve_homes_by_bytes(pool, main_homes, homes_commit, one_each_ram,
                                                                 unified_gpu_reserve, plan_extra + tier_extra, want_ram, min_main)
                    : core::policy::unified_carve_homes(pool, main_homes, one_each, one_each_ram, unified_gpu_reserve,
                                                        plan_extra + tier_extra, want_ram, min_main);
                main_homes -= carve;
            }
            ram_slots = ram_in();
            homes_ = core::policy::plan_homes(n_expert_, main_homes, peer_slots, ram_slots, ram_cap);
        }
    }
    // Compact v8 peer slots require pinned peer homes (no move_to_peer swaps), so fall back to max_blob capacity
    // whenever experts spill to the file.
    if (homes_.file > 0 && any_per_expert && !peers_.empty() && peer_slots > uniform_peer_slots) {
        peer_slots = uniform_peer_slots;
        homes_ = core::policy::plan_homes(n_expert_, main_homes, peer_slots, ram_slots, ram_cap);
    }
    const bool use_compact_est = any_per_expert && homes_.ram > 0 && homes_.file == 0;
    const uint64_t ram_extra = (homes_.file == 0 && homes_.main == 0 && homes_.peer == 0) ? 0 : 1;
    uint64_t est_ram_bytes =
        use_compact_est ? ((homes_.main + homes_.peer) > 0 ? cold_ram_bytes(homes_.main + homes_.peer) : compact_ram_total)
                        : ((uint64_t) homes_.ram + ram_extra) * one_each_ram;
    uint64_t ram_floor = platform::effective_ram_reserve(hm, ram_reserve, true) + plan_extra + tier_extra +
                         (homes_.ram > 0 ? core::pin_tracking_bytes(est_ram_bytes) : 0);
    // What the tiers' plans add up to against the free RAM the machine showed: a split's tiers plan one after another
    // against the same RAM, and the load commits the sum, so a sum past the free RAM runs the guard down mid-load
    const uint64_t planned_before = reads.planned_ram_bytes;
    reads.planned_ram_bytes += est_ram_bytes;
    if (reads.planned_ram_bytes > free_raw)
        basalt::log::warn("basalt generate",
                          "the expert tiers plan %lld MiB of RAM between them; %lld MiB is free - the load will run "
                          "past the free RAM and the guard will stop it (%lld MiB planned before this tier)",
                          (long long) (reads.planned_ram_bytes >> 20), (long long) (free_raw >> 20),
                          (long long) (planned_before >> 20));
    // the base arena (homes, or copies a long prompt borrows) leaves its reserve free; plan_ext() sizes what fills it
    // beside a short prompt
    reserve_ = reserve.beside_homes;
    if (s_.kv_floor_bytes > 0) {
        const uint64_t room = homes_.main > 0 ? floor_credit(homes_room(homes_.main)) : floor_credit(reserve.copies);
        if (s_.kv_floor_bytes > room)
            basalt::log::info(s_.area.c_str(), "the KV floor's %.0f MiB: %.0f MiB (one conversation at most) in the caches' room beside the "
                              "expert slots, the base placement is sized from %.0f MiB less for the rest", (double) s_.kv_floor_bytes / 1048576.0, (double) room / 1048576.0,
                              (double) (s_.kv_floor_bytes - room) / 1048576.0);
        else
            basalt::log::info(s_.area.c_str(), "the KV floor's %.0f MiB fit the caches' room beside the expert slots: the base placement is as without it",
                              (double) s_.kv_floor_bytes / 1048576.0);
    }
    modules_ = reserve.modules;
    per_layer_ = homes_.main > 0 ? homes_.main : copies;
    if (homes_.main == 0 && per_layer_ < s_.top_k) {
        // A card cap below one token's pick count is not tight memory, it is a configuration that cannot run: with
        // nothing resident on the card, every picked expert lands in a card copy, so `top_k` copies per layer are the
        // floor whatever the machine has.
        if (cap_per_layer_ >= 0 && cap_per_layer_ < s_.top_k)
            err = s_.name + ": asks for " + std::to_string(cap_per_layer_) + " expert(s) per layer on the card, but a"
                  " token routes to " + std::to_string(s_.top_k) + " and each needs a card copy of its own, so the"
                  " floor is " + std::to_string(s_.top_k) + " (--expert-cache or --diag-tier-vram)";
        else
            err = s_.name + ": not enough device memory for the expert tier";
        return false;
    }
    if (!open_base(per_layer_, err)) return false;
    if (any_per_expert && !peers_.empty() && homes_.file == 0) {
        // Refine compact peer homes against each layer's exact base_n(l) rank offset now that open_base() has settled it.
        int cur_peer = homes_.peer;
        int cur_ram = homes_.ram;
        for (int iter = 0; iter < 2; ++iter) {
            std::vector<int> off((size_t) n_layers_, 0);
            for (int l = 0; l < n_layers_; ++l)
                off[(size_t) l] = homes_.main > 0 ? homes_.main : std::min((int) base_n(l), cur_ram);
            const int exact_peer = std::min(peer_compact_count(off), n_expert_ - homes_.main);
            const int next_peer = std::max(0, exact_peer);
            const int next_ram = n_expert_ - homes_.main - next_peer;
            if (next_peer == cur_peer) break;
            cur_peer = next_peer;
            cur_ram = next_ram;
        }
        const uint64_t new_cold = (homes_.main + cur_peer) > 0 ? cold_ram_bytes(homes_.main + cur_peer) : compact_ram_total;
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
        } else {
            peer_compact_ = false;
            homes_.peer = std::min(homes_.peer, uniform_peer_slots);
            homes_.ram = std::min(ram_slots, n_expert_ - homes_.main - homes_.peer);
            homes_.file = n_expert_ - homes_.main - homes_.peer - homes_.ram;
        }
    }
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
        const uint64_t room = core::ram_tier_room(ram_avail_for(usable, main_homes), plan_extra + tier_extra, true);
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
            ram_floor = platform::effective_ram_reserve(hm, ram_reserve, true) + plan_extra + tier_extra +
                        core::pin_tracking_bytes(est_ram_bytes);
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
    res_.assign((size_t) n_layers_ * n_expert_, -1);
    stamp_.assign((size_t) n_layers_ * n_expert_, 0);
    if (s_.victim_half_life > 0) looks_.assign((size_t) n_layers_ * n_expert_, 0);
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
        std::optional<platform::MappedFile> mf = platform::MappedFile::open_ro(s_.path, &err);
        if (!mf) return false;
        file_ = std::move(*mf);
        platform::ram_guard_reclaim_view(file_.data(), file_.size());
    }
    // The adapters using this tier apply the NVFP4 scale tail to all three projections during prefill.
    auto uniform_scales = [&](int gu, int down) {
        if ((gu == GGML_TYPE_NVFP4) == (down == GGML_TYPE_NVFP4)) return true;
        err = "expert tier: prefill requires NVFP4 on all three projections or none";
        return false;
    };
    for (int l = 0; l < n_layers_; ++l) {
        const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
        // A layer with no expert blob (a model's dense lead layers, which the model itself never looks up) has no
        // expert to compute, so no format to build either: its types come from the pack as 0, and asking for a dot
        // product for those would stop a start that has nothing wrong with it.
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
    // v8: a layer whose experts have types of their own gets one format per expert; a uniform model keeps this empty.
    // Prefer per-expert specs passed on ExpertTierSpec::Layer (works in single-card and split mode), falling back to
    // the global expert_layout() singleton when a caller loaded it instead.
    if (any_per_expert) {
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
    act_stride_ = kernels::cpu::native_act_stride();   // the layout is loaded before the tier (an EXL3 layer's floats are wider)
    for (const kernels::cpu::NativeFmt& f : fmt_) act_stride_ = std::max(act_stride_, f.act_bytes);
    for (const kernels::cpu::NativeFmt& f : fmt_at_) act_stride_ = std::max(act_stride_, f.act_bytes);
    act_stride_ = (act_stride_ + 63) / 64 * 64;
    act_ = (uint8_t*) platform::alloc_aligned(act_stride_ * kMaxRows, 64);
    const kernels::cpu::PoolAffinity affinity = s_.pool_affinity_given ? s_.pool_affinity : kernels::cpu::PoolAffinity::All;
    if (s_.shared_pool)
        pool_ = s_.shared_pool;   // the second card's tier joins the first's pool: the workers run once for both cards
    else
        pool_ = std::make_shared<kernels::cpu::ExpertPool>(
            kernels::cpu::start_pool_workers(s_.pool_workers, s_.pool_affinity_given, affinity), affinity);

    if (!load_ram(reads, err)) return false;
    // Host VMM spans physically commit RAM during load_ram(), so the OS already deducts them from subsequent
    // free-RAM readings; leave only uncommitted bytes in planned_ram_bytes so later split tiers do not double-count.
    uint64_t committed_vmm = 0;
    for (const core::RamAllocation& a : ram_allocations_)
        if (a.allocation_pinned()) committed_vmm += a.capacity();
    const uint64_t deduct = std::min(est_ram_bytes, committed_vmm);
    reads.planned_ram_bytes = reads.planned_ram_bytes > deduct ? reads.planned_ram_bytes - deduct : 0;
    if (homes_.file > 0 && (cover_ > 0 || direct_vram_ssd_)) {
        // An automatically sized split stage or peer tier can use all the RAM above the reserve. Ask for refills
        // that bypass the file cache so cache growth between requests does not trip the RAM guard.
        // Explicit tiers keep the usual policy for a mapped pack. Whether those reads use the cache depends on
        // the platform and file system.
        const bool refill_around_cache = !ram_given && (split_stage() || !peers_.empty());
        if (!reads_.open(s_.path, s_.fd, err, /*mapped_elsewhere=*/!refill_around_cache)) return false;
        if (!direct_vram_ssd_) uses_.assign((size_t) n_layers_ * n_expert_, 0);
    }
    if (s_.admit_uses > 0) uses_.assign((size_t) n_layers_ * n_expert_, 0);
    // what the start picked by itself, on the server's auto line; secondary split tiers joining a shared pool omit a
    // second stdout relay line (their own RAM/VRAM details still go to the engine log below)
    if (!s_.shared_pool) {
        uint64_t resident_bytes = 0;
        for (int l = 0; l < n_layers_; ++l)
            resident_bytes += (!ram_compact_.empty() && ram_compact_[(size_t) l])
                                  ? ram_compact_span_[(size_t) l]
                                  : s_.layers[(size_t) l].blob_bytes * (uint64_t) cover_;
        std::printf("auto flags: resident %.1f GB, pool-workers %d\n",
                    (double) resident_bytes / 1e9, pool_->workers());   // the server keeps the words after the name
        std::fflush(stdout);
    }
    const bool commit = hm.commit_short();   // "free" is then the free commit charge, which bounds the reading
    basalt::log::info("basalt generate", "RAM floor %.1f GiB of %.1f GiB free%s%s", (double) ram_floor / 1073741824.0,
                      (double) avail / 1073741824.0, commit ? " commit charge" : "",
                      commit ? (platform::commit_headroom_note() + "; a larger page file raises it").c_str() : "");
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
    basalt::log::info(s_.area.c_str(), "expert homes of %d per layer: main card %d, second card %d, RAM %d, file %d; main card copies %lld "
                 "(%.0f MiB free as the tier opened)",
                 n_expert_, homes_.main, homes_.peer, homes_.ram, homes_.file, (long long) (per_layer_ + ext_per_layer_ - homes_.main),
                 (double) free_b / 1048576.0);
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
    // the RAM the tier took emptied the file cache; with no expert read from the file, it takes the token embedding back
    if (homes_.file == 0 && s_.host.ram_only) s_.host.ram_only();
    return true;
}

// Second card `card` (1 = the first): its plain slots, then its prompt share's buffers, before the slots are sized.
bool ExpertTier::peer_card(size_t card, int device, std::string& err) {
    auto is_exl3_or_stq = [](int t) {
        return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t);
    };
    std::string pe;
    auto p = std::make_unique<core::PeerExperts>();
    p->set_lead_quantizer(s_.lead_quantizer);
    bool ok = p->open_plain(device, n_layers_, n_expert_, s_.n_embd, s_.n_ff, peer_rows_, pe);
    if (ok) {
        const auto& lay = kernels::cpu::expert_layout();
        for (int l = 0; l < n_layers_; ++l) {
            const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
            std::vector<int> gu_types, d_types;
            if (el.has_per_expert()) {
                gu_types = el.expert_gu_type;
                d_types = el.expert_d_type;
            } else if (!lay.expert_bytes.empty() && lay.n_layers == n_layers_ && lay.has_per_expert(l)) {
                gu_types = lay.expert_gu_type[(size_t) l];
                d_types = lay.expert_d_type[(size_t) l];
            }
            bool layer_stq = is_exl3_or_stq(el.gu_type) || is_exl3_or_stq(el.d_type);
            if (!layer_stq)
                for (int t : gu_types)
                    if (is_exl3_or_stq(t)) { layer_stq = true; break; }
            if (!layer_stq)
                for (int t : d_types)
                    if (is_exl3_or_stq(t)) { layer_stq = true; break; }
            if (layer_stq && !p->set_stq_layer(l, std::move(gu_types), std::move(d_types), pe)) {
                ok = false;
                break;
            }
        }
        if (ok) {
            peers_.push_back(std::move(p));
            ok = open_share(card - 1, pe);
        }
    }
    if (!ok) err = s_.name + ": a second card cannot open: " + pe;
    return ok;
}

// Every card is open with its share's buffers, so its room is what its slots will get.
uint64_t ExpertTier::peer_room(size_t card) const { return peers_[card - 1]->room(); }

// The blocks of layers, one slot of each layer as one_each counts them (bigger late layers go to more cards).
model::PeerSpec ExpertTier::peer_spec() const {
    model::PeerSpec s;
    s.deal = model::PeerDeal::Blocks;
    for (int l = 0; l < n_layers_; ++l) s.unit.push_back((s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256);
    s.block_most = n_expert_;
    uint64_t prefill_keep = 0;
    if (s_.peer_prefill_reserve_bytes > 0 && !peers_.empty()) {
        uint64_t min_room = peers_[0]->room();
        for (size_t c = 1; c < peers_.size(); ++c) min_room = std::min(min_room, peers_[c]->room());
        prefill_keep = peer_prefill_keep(min_room);
    }
    s.reserve = ((uint64_t) std::max(s_.peer_reserve_mib, 0) << 20) + prefill_keep;
    if (!s_.peer_reserves_mib.empty()) {
        s.reserves.reserve(peers_.size());
        for (size_t c = 0; c < peers_.size(); ++c) s.reserves.push_back(((uint64_t) std::max(s_.peer_reserve_for(c), 0) << 20) + prefill_keep);
    }
    s.main_holds_all = main_homes_ >= n_expert_;
    return s;
}

// Each card's block, then each block's prompt-share prices.
bool ExpertTier::peer_place(const model::PeerPlacement& p, std::string&) {
    blocks_ = {};
    for (size_t c = 1; c < p.first.size(); ++c) {
        blocks_.lo.push_back(p.first[c]);
        blocks_.hi.push_back(p.end[c]);
        for (int l = p.first[c]; l < p.end[c]; ++l) layer_card_[(size_t) l] = (int) c - 1;
    }
    // Split homes: card c's share of a layer is its block's bytes of the deal over one slot in every layer, so no card
    // holds more than the block deal gave it. The blocks stay as each layer's prompt-share card.
    split_ = {};
    bool per_expert = false;
    for (const ExpertTierSpec::Layer& el : s_.layers) per_expert = per_expert || el.has_per_expert();
    if (s_.peer_split && blocks_.lo.size() > 1 && p.homes > 0 && !per_expert) {
        std::vector<uint64_t> block_unit(blocks_.lo.size(), 0);
        uint64_t all_unit = 0;
        for (size_t c = 0; c < blocks_.lo.size(); ++c)
            for (int l = blocks_.lo[c]; l < blocks_.hi[c]; ++l) {
                const uint64_t u = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
                block_unit[c] += u;
                all_unit += u;
            }
        const std::vector<int> per = core::policy::split_counts(p.homes, block_unit, all_unit);
        bool every = true;
        for (int k : per) every = every && k > 0;
        if (every) split_ = core::policy::split_homes(per);
    }
    fill_share_rates();
    return true;
}

std::string ExpertTier::peer_main() const {
    char b[160];
    std::snprintf(b, sizeof b, "dense, KV, %lld of %d experts per layer (%.1f GiB)", (long long) per_layer_, n_expert_, cache_.gib());
    return b;
}

int ExpertTier::peer_take(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                          int tokens, double pre_route_cycles) const {
    if (rates_.empty()) return 0;
    const prefill::ShareRates& r = rates_[(size_t) layer];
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
                              act_bytes, out_cap, peer_lead);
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
    auto is_exl3_or_stq = [](int t) {
        return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t);
    };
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

// Each layer's prompt-share prices, from the main card and the card that holds the layer (blocks_ is set).
void ExpertTier::fill_share_rates() {
    int main_dev = 0;
    cudaGetDevice(&main_dev);
    const core::DeviceRates r0 = core::device_rates(main_dev);
    rates_.assign((size_t) n_layers_, {});
    const double rows0_cal = core::calibrate_rows_per_sec(main_dev, s_.n_embd, s_.n_ff);
    for (size_t card = 0; card < blocks_.lo.size() && card < peers_.size(); ++card) {
        const int peer_dev = peers_[card]->device();
        core::DeviceRates r1 = core::device_rates(peer_dev);
        const double rows1_cal = core::calibrate_rows_per_sec(peer_dev, s_.n_embd, s_.n_ff);
        // No driver-reported link (integrated GPUs): device_rates leaves
        // link_bytes 0 and plan_stq_peer_split early-returns (no re-pricing
        // ever). Measure the card's host<->device copy rate instead so the
        // planner can decide.
        if (r1.link_bytes <= 0.0) {
            const double measured = core::calibrate_link_bytes(peer_dev);
            if (measured > 0.0) {
                basalt::log::info("basalt", "peer %d: no driver link rate; measured host<->device %.1f GB/s",
                                  peer_dev, measured / 1e9);
                r1.link_bytes = measured;
            }
        }
        const double macs = 3.0 * (double) s_.n_embd * (double) s_.n_ff;
        basalt::log::info("basalt", "rate calibration: main rows/s measured %.0f (model %.0f), "
                                    "peer %d rows/s measured %.0f (model %.0f)%s",
                          rows0_cal, r0.sm_hz * prefill::kMmqMacsPerSmCycle / macs, peer_dev,
                          rows1_cal, r1.sm_hz * prefill::kMmqMacsPerSmCycle / macs,
                          (rows0_cal > 0.0 && rows1_cal > 0.0) ? "" : " (fallback: model pricing)");
        for (int l = blocks_.lo[card]; l < blocks_.hi[card]; ++l) {
            rates_[(size_t) l] = prefill::share_rates(r0.link_bytes, r0.sm_hz, r1.link_bytes, r1.sm_hz,
                                                      s_.n_embd, s_.n_ff, rows0_cal, rows1_cal);
        }
    }
}

program::ExpertSpill ExpertTier::spill() const {
    uint64_t one_each = 0;
    for (const ExpertTierSpec::Layer& e : s_.layers) one_each += e.blob_bytes;
    return {(int64_t) n_layers_ * homes_.file, (int64_t) n_layers_ * n_expert_, one_each * (uint64_t) homes_.file};
}

bool ExpertTier::has_per_expert(int layer) const {
    if (s_.layers[(size_t) layer].has_per_expert()) return true;
    const auto& lay = kernels::cpu::expert_layout();
    return !lay.expert_bytes.empty() && lay.n_layers == n_layers_ && lay.has_per_expert(layer);
}

uint64_t ExpertTier::layer_bytes(int layer) const {
    const ExpertTierSpec::Layer& el = s_.layers[(size_t) layer];
    if (el.has_per_expert()) {
        uint64_t n = 0;
        for (uint64_t b : el.expert_bytes) n += b;
        return n;
    }
    const auto& lay = kernels::cpu::expert_layout();
    if (!lay.expert_bytes.empty() && lay.n_layers == n_layers_ && lay.has_per_expert(layer))
        return lay.layer_total_bytes(layer);
    return el.blob_bytes * (uint64_t) n_expert_;
}

uint64_t ExpertTier::blob_bytes_at(int layer, int e) const {
    const ExpertTierSpec::Layer& el = s_.layers[(size_t) layer];
    if (el.has_per_expert()) return el.expert_bytes[(size_t) e];
    const auto& lay = kernels::cpu::expert_layout();
    if (!lay.expert_bytes.empty() && lay.n_layers == n_layers_ && lay.has_per_expert(layer))
        return lay.blob_size(layer, e);
    return el.blob_bytes;
}

uint64_t ExpertTier::blob_rel_off_at(int layer, int e) const {
    const ExpertTierSpec::Layer& el = s_.layers[(size_t) layer];
    if (el.has_per_expert()) return el.expert_offset[(size_t) e];
    const auto& lay = kernels::cpu::expert_layout();
    if (!lay.expert_bytes.empty() && lay.n_layers == n_layers_ && lay.has_per_expert(layer))
        return lay.expert_off[(size_t) layer][(size_t) e];
    return (uint64_t) e * el.blob_bytes;
}

uint64_t ExpertTier::blob_off_at(int layer, int e) const {
    return s_.range.offset + s_.layers[(size_t) layer].offset + blob_rel_off_at(layer, e);
}

uint8_t* ExpertTier::ram_ptr(int layer, int e) const {
    if (!ram_compact_.empty() && ram_compact_[(size_t) layer])
        return ram_[(size_t) layer] + (size_t) ram_compact_off_[(size_t) layer * n_expert_ + (size_t) e];
    const int32_t r = ram_idx_[(size_t) layer * n_expert_ + e];
    return ram_[(size_t) layer] + (size_t) r * (size_t) s_.layers[(size_t) layer].blob_bytes;
}

}  // namespace basalt::core
