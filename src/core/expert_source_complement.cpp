// src/core/expert_source_complement.cpp - the file-backed source: planning, pinning and releasing the RAM complement.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/clock.hpp"

#include "basalt/core/pinned.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/quantize_act.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::core {

namespace {

// the RAM a copy may take: what page-locked memory may take when it is `pinned`
bool read_host_memory(basalt::platform::HostMemory& m, uint64_t& bytes, bool pinned) {
    if (!basalt::platform::host_available_memory(m)) return false;
    bytes = pinned ? m.pinnable : m.available;
    return m.available > 0;
}

basalt::platform::HostMemory total_host_memory(const basalt::platform::HostMemory& hm, uint64_t fallback_phys) {
    const uint64_t total = basalt::platform::total_physical_memory();
    const uint64_t phys = total > 0 ? total : (hm.host_available > 0 ? hm.host_available : fallback_phys);
    return hm.capacity(phys);
}

}  // namespace

namespace {

uint64_t complement_fingerprint(const std::string& path, const std::string& identity, uint64_t file_off, uint64_t bytes,
                                const std::vector<uint64_t>& offsets) {
    uint64_t h = 14695981039346656037ull;
    h = mix_canonical_path(h, path);
    h = fnv1a64(reinterpret_cast<const uint8_t*>(identity.data()), identity.size(), h);
    h = fnv1a64(reinterpret_cast<const uint8_t*>(&file_off), sizeof(file_off), h);
    h = fnv1a64(reinterpret_cast<const uint8_t*>(&bytes), sizeof(bytes), h);
    if (!offsets.empty())
        h = fnv1a64(reinterpret_cast<const uint8_t*>(offsets.data()), (uint64_t) offsets.size() * sizeof(uint64_t), h);
    return h;
}

}  // namespace

bool FileExpertSource::plan_cache_complement(
    LoadPlan& load_plan, const ExpertCache& cache, std::string& err, bool pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank,
    bool allow_empty, bool peer_start, const std::vector<int64_t>* victim_quota,
    int64_t prompt_lend_from, int64_t prompt_lend_hi) {
    err.clear();
    complement_reserved_.clear();   // a failed plan's marks must not leak into a quota-free retry
    const uint64_t ram_res = platform::ram_reserve();
    headroom_bytes = std::max(headroom_bytes, ram_res);   // never lock into the reserve
    const uint64_t extra_headroom = headroom_bytes - ram_res;
    bool budgeted = budget_bytes > 0;   // (a budget clamped to a room of 0 still ranks: it keeps none)
    const uint64_t explicit_budget = budget_bytes;   // an explicit resident budget keeps the packed shared key below
    const auto pin_t0 = std::chrono::steady_clock::now();
    if (base_ == nullptr) { err = "FileExpertSource: open the mapped experts before pinning a complement"; return false; }
    if (complement_ready_) { err = "FileExpertSource: the cache complement is already pinned"; return false; }
    if (!cache.valid()) { err = "FileExpertSource: the GPU expert cache is not open"; return false; }
    if (cache.fills() != cache.resident()) {
        err = "FileExpertSource: the GPU expert cache is not fully filled";
        return false;
    }
    const cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        err = std::string("FileExpertSource: GPU expert cache is not ready: ") + cudaGetErrorString(sync);
        (void) cudaGetLastError();
        return false;
    }

    // Page-aligned slots let registration cut at any expert without splitting its GPU mapping.
    const uint64_t alignment = pin ? std::max<uint64_t>(1, platform::system_page_size()) : 1;
    const auto stride = [alignment](uint64_t bytes) { return detail::cache_complement_stride(bytes, alignment); };
    std::vector<uint64_t> layer_strides(layer_blob_bytes_.size());
    std::transform(layer_blob_bytes_.begin(), layer_blob_bytes_.end(), layer_strides.begin(), stride);
    // v8: a per-expert layer's places hold the experts' exact bytes, so the plan packs those (strided) instead
    const std::vector<uint64_t>* plan_expert_bytes = expert_bytes_.empty() ? nullptr : &expert_bytes_;
    std::vector<uint64_t> expert_strides;
    if (plan_expert_bytes != nullptr) {
        expert_strides.resize(expert_bytes_.size());
        std::transform(expert_bytes_.begin(), expert_bytes_.end(), expert_strides.begin(), stride);
    }
    const auto size_at = [&](int64_t layer, int64_t expert) -> uint64_t {
        return plan_expert_bytes != nullptr ? expert_strides[(size_t) layer * (size_t) n_expert_ + (size_t) expert]
                                            : layer_strides[(size_t) layer];
    };
    // The GPU cache's experts, and the bytes each slot's expert takes here (for the lend region below).
    const int64_t n_slots = cache.slots();
    std::vector<std::pair<int32_t, int32_t>> primary_gpu_pairs;
    std::vector<int32_t> pair_slot;
    std::vector<uint64_t> slot_bytes((size_t) std::max<int64_t>(n_slots, 0), 0);
    primary_gpu_pairs.reserve((size_t) cache.resident());
    pair_slot.reserve((size_t) cache.resident());
    for (int64_t layer = 0; layer < n_layers_; ++layer) {
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const int32_t slot = cache.slot_of(layer, expert);
            if (slot == kNotResident) continue;
            primary_gpu_pairs.emplace_back((int32_t) layer, (int32_t) expert);
            pair_slot.push_back(slot);
            if (slot >= 0 && slot < n_slots) slot_bytes[(size_t) slot] = size_at(layer, expert);
        }
    }
    const std::vector<uint64_t>* plan_expert_strides = expert_strides.empty() ? nullptr : &expert_strides;
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_strides, primary_gpu_pairs,
                                            additional_gpu_pairs, offsets, bytes, err, plan_expert_strides)) return false;
    const bool what_fits = budget_bytes == kResidentWhatFits;   // the soft mode's second try
    basalt::platform::HostMemory budget_hm;
    bool have_budget_hm = false;
    uint64_t budget_physical = 0;   // the RAM reading a budget was sized from (0: no budget)
    uint64_t budget_room = 0;       // the room a forced budget was sized to reach (total RAM capped by a container)
    bool forced_budget = false;
    bool synthesized_budget = false;   // a budget derived here, not supplied by the caller
    // The free places after the experts (see set_spares).  A swap takes a place of its layer's blob size and gives one
    // of the same size back, so each size keeps its own share of the n places: its layers' share, at least 8.
    std::vector<std::pair<uint64_t, int64_t>> spare_sizes;   // (blob bytes, places)
    uint64_t spare_bytes = 0;
    uint64_t max_spare_blob = 0;
    if (spares_want_ > 0 && n_layers_ > 0) {
        for (const uint64_t b : layer_blob_bytes_) {
            if (b == 0) continue;
            auto it = std::find_if(spare_sizes.begin(), spare_sizes.end(), [&](const auto& x) { return x.first == b; });
            if (it == spare_sizes.end()) spare_sizes.emplace_back(b, 1);
            else ++it->second;
        }
        for (auto& [b, n] : spare_sizes) {
            n = std::max<int64_t>(8, (spares_want_ * n + n_layers_ - 1) / n_layers_);
            const uint64_t sb = stride(b);
            spare_bytes += (uint64_t) n * sb;
            max_spare_blob = std::max(max_spare_blob, sb);
        }
    }

    // Under the Windows driver model (Windows, and WSL2, which reaches the GPU through the Windows driver) a
    // page-locked complement is bounded by what the machine will really pin, budget or not: free RAM is not that
    // bound, and an oversized pin leaves the allocations that follow to fail.  The complement takes at most 45% of
    // total RAM there, under the page-lock ceiling.  A native Linux driver pins whatever RAM is free and charges no
    // other limit, so there the pin is bounded by the free RAM above the reserve, as any RAM copy is.
    const bool wddm_pin = platform::kBoundHostRegistration || platform::gpu_memory_pages();
    if (wddm_pin && budget_bytes == 0 && pin && rank != nullptr && !rank->empty()) {
        basalt::platform::HostMemory hm;
        uint64_t physical = 0;
        if (read_host_memory(hm, physical, pin)) {
            uint64_t room = ram_tier_room(hm, ram_res, pin, extra_headroom);
            const uint64_t total = basalt::platform::total_physical_memory();
            room = detail::pinned_arena_roof(room, total);
            uint64_t vmm_limit = 0;
            std::string vmm_why;
            bool vmm_bounded = false;
            if constexpr (platform::kBoundHostRegistration) {
                const uint64_t card_slots = (uint64_t) cache.mapped_bytes();
                if (host_vmm_available_budget(vmm_limit, vmm_why, complement_all_devices_, nullptr, card_slots)) {
                    uint64_t min_eligible = std::numeric_limits<uint64_t>::max();
                    for (const auto& pr : *rank) {
                        if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers_ || pr.second >= n_expert_) continue;
                        const size_t i = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                        if (offsets[i] == kNoComplement) continue;
                        min_eligible = std::min(min_eligible, size_at(pr.first, pr.second));
                    }
                    if (min_eligible == std::numeric_limits<uint64_t>::max()) min_eligible = 0;
                    const uint64_t bounded = pinned_arena_vmm_bound(room, vmm_limit, vmm::host_granularity(),
                                                                    min_eligible, spare_bytes, max_spare_blob);
                    vmm_bounded = bounded < room;
                    room = bounded;
                }
            }
            char vmm_note[64] = "";
            if (vmm_bounded)
                std::snprintf(vmm_note, sizeof vmm_note, ", host VMM limit %.2f GiB",
                              (double) vmm_limit / 1073741824.0);
            if (total > 0)
                basalt::log::info("basalt",
                                  "FileExpertSource: page-locked complement bounded to %.2f GiB: at most %llu%% of the "
                                  "%.2f GiB total RAM, %.2f GiB pinnable%s",
                                  (double) room / 1073741824.0,
                                  (unsigned long long) detail::kPinnedArenaRoofPercent,
                                  (double) total / 1073741824.0, (double) physical / 1073741824.0, vmm_note);
            else
                basalt::log::info("basalt",
                                  "FileExpertSource: page-locked complement bounded to %.2f GiB: %.2f GiB pinnable "
                                  "(no total RAM reading, no roof)%s",
                                  (double) room / 1073741824.0, (double) physical / 1073741824.0, vmm_note);
            budget_bytes = room;
            synthesized_budget = true;
            budget_hm = hm;
            have_budget_hm = true;
            budget_physical = physical;
            budgeted = true;   // ranks and packs to that room, as a --resident-budget-gib start does
        }
    }
    if (budget_bytes > 0) {
        // CS-T: a RAM budget.  The complement's experts in `rank` order (the expert profile, hottest first) while
        // they fit, the rest left on the mapped files; clamped to what the RAM has room for.
        uint64_t physical = budget_physical;
        if (!have_budget_hm) {
            if (!read_host_memory(budget_hm, physical, pin)) {
                err = "FileExpertSource: cannot determine available RAM for --resident-budget-gib";
                return false;
            }
            have_budget_hm = true;
            budget_physical = physical;
        }
        const uint64_t room_avail = ram_tier_room(budget_hm, ram_res, pin, extra_headroom);
        uint64_t room = room_avail;
        if (!what_fits && !pin) {
            // A forced --resident-budget-gib may reach into the RAM the machine has in total, not only what is free
            // now: the page cache the load drops is not free RAM, and the budget is what the copy will hold.
            const basalt::platform::HostMemory total_hm = total_host_memory(budget_hm, physical);
            room = std::max(room_avail, ram_tier_room(total_hm, ram_res, pin, extra_headroom));
        }
        budget_room = room;
        if (synthesized_budget) budget_room = std::min(budget_room, budget_bytes);   // the derived roof caps the whole arena, swap places included
        const uint64_t eff_headroom = platform::effective_ram_reserve(budget_hm, ram_res, pin) + extra_headroom;
        if (budget_bytes > room) {
            if (what_fits || pin) {
                basalt::log::info("basalt", "FileExpertSource: RAM room for the complement: %.2f GiB (%.2f GiB %s "
                                     "minus %.0f GiB reserve and the page tracking)",
                             (double) room / 1073741824.0, (double) physical / 1073741824.0,
                             pin ? "pinnable" : "available",
                             (double) eff_headroom / 1073741824.0);
                budget_bytes = room;
            } else {
                basalt::log::warn("basalt", "FileExpertSource: forcing --resident-budget-gib %.2f over estimated room %.2f GiB "
                                     "(%.2f GiB available minus %.0f GiB reserve and the page tracking)",
                             (double) budget_bytes / 1073741824.0, (double) room_avail / 1073741824.0,
                             (double) physical / 1073741824.0, (double) eff_headroom / 1073741824.0);
                forced_budget = true;
            }
        } else if (!pin && budget_bytes > room_avail && !what_fits) {
            forced_budget = true;
        }
    }
    uint64_t lend_cap = std::numeric_limits<uint64_t>::max();   // the RAM the lend region and the spares may fill up to
    bool empty_deferred = false;   // a zero-room packed plan deferred until a canonical attach has been tried
    std::string deferred_err;
    uint64_t plan_bytes = 0;   // the packed plan's bytes before budget ranking truncation
    const int64_t lend_from_requested = lend_from_slot;   // budget ranking may clear lend_from_slot; a canonical attach still backs the requested range
    const bool lend_requested = lend_from_requested >= 0 && lend_from_requested < n_slots;
    // The lend region stays in a page-locked arena too, while the complement, the swap places and the region fit the
    // budget (the roof, on the derived path); a region that would pass it shrinks below (choose_resident_room).
    // On a peer start the derived roof keeps the experts and the places alone (complement_lend_room).
    const uint64_t lend_room =
        what_fits ? 0 : detail::complement_lend_room(synthesized_budget, peer_start, budget_bytes, bytes + spare_bytes);
    if (synthesized_budget && peer_start && lend_from_slot >= 0 && !what_fits)
        basalt::log::info("basalt", "FileExpertSource: no lend region in the page-locked complement: the experts run on "
                             "more than one card, so the complement and the swap places take the roof alone");
    if (lend_room > 0) {
        // the budget holds every expert of the complement and the free places for the adaptive swaps: none is left to
        // the files, and the prompt path's lend region is kept in what the budget has left (a budget that holds the
        // experts but not the free places keeps them as before: the swaps would lose their places)
        basalt::log::info("basalt", "FileExpertSource: RAM budget %.2f GiB holds the %.2f GiB of experts the GPU cache does "
                             "not hold; the prompt path's lend region takes the rest of it",
                     (double) budget_bytes / 1073741824.0, (double) bytes / 1073741824.0);
        lend_cap = lend_room;
    } else if (budgeted) {
        plan_bytes = bytes;
        std::vector<uint64_t> ranked(offsets.size(), kNoComplement);
        uint64_t at = 0;
        int64_t held = 0;
        // The places have to fit in the RAM the budget may reach: pack the experts to the budget, but never past what
        // leaves the places room beside it.  A budget with room to spare beside it keeps its experts whole.  A forced
        // budget may reach into the total RAM, not only the free reading.
        const uint64_t pack_room = (forced_budget || synthesized_budget)
                                       ? budget_room
                                       : ram_tier_room(budget_hm, ram_res, pin, extra_headroom);
        const uint64_t pack_bytes = ram_tier_pack_bytes(budget_bytes, pack_room, spare_bytes, max_spare_blob);
        if (rank != nullptr)
            for (const auto& pr : *rank) {
                if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers_ || pr.second >= n_expert_) continue;
                const size_t i = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                if (offsets[i] == kNoComplement || ranked[i] != kNoComplement) continue;   // on a GPU, or twice
                const uint64_t b = size_at(pr.first, pr.second);
                if (b > pack_bytes - at) continue;
                ranked[i] = at;
                at += b;
                ++held;
            }
        if ((what_fits || synthesized_budget) && held == 0) {
            if (!allow_empty) {   // nothing to keep - the caller's plain mmap fallback, not an empty copy
                if (explicit_budget == 0 && (plan_bytes > 0 || lend_requested) &&
                    !SharedRamRegion::env_group().empty()) {
                    // a canonical attacher reuses the owner's region and needs no local room: defer
                    // the failure until the shared complement has been tried (enforced below)
                    empty_deferred = true;
                    deferred_err = "FileExpertSource: the RAM has no room for any expert of the complement";
                    basalt::log::warn("basalt", "%s; deferring until the shared complement is tried", deferred_err.c_str());
                } else {
                    err = "FileExpertSource: the RAM has no room for any expert of the complement";
                    return false;
                }
            }
            basalt::log::info("basalt", "FileExpertSource: the complement starts empty for a later top-up");
        }
        basalt::log::info("basalt", "FileExpertSource: RAM budget %.2f GiB: %lld of the %.2f GiB of experts the GPU cache does "
                             "not hold, by profile rank; the rest are read from the files",
                     (double) budget_bytes / 1073741824.0, (long long) held, (double) bytes / 1073741824.0);
        offsets.swap(ranked);
        bytes = at;
        lend_from_slot = -1;
    }

    const bool lend = lend_from_slot >= 0 && lend_from_slot < n_slots;
    bool room_short = false;   // the size check below deferred until the shared complement has been tried
    std::string room_err;
    if (empty_deferred) { room_short = true; room_err = deferred_err; }
    uint64_t budget = std::numeric_limits<uint64_t>::max();
    if (bytes > 0 || lend || empty_deferred || lend_requested) {
        // with a budget, the reading it was sized from - a second reading a few MB lower (the engine's own allocations,
        // the file cache) could fail a budget the first one had clamped.  (A budget that leaves experts to the files turns
        // `lend` off.)
        basalt::platform::HostMemory hm = budget_hm;
        uint64_t physical = budget_physical;
        if (!have_budget_hm && !read_host_memory(hm, physical, pin)) {
            err = "FileExpertSource: cannot determine available RAM for the resident-memory safety check";
            return false;
        }
        budget = std::min(synthesized_budget ? budget_room : ram_tier_room(hm, ram_res, pin, extra_headroom), lend_cap);
        if (forced_budget) {
            // a forced --resident-budget-gib may reach into the RAM the machine has in total, not only what is free now
            const basalt::platform::HostMemory total_hm = total_host_memory(hm, physical);
            budget = std::max(budget, std::min(ram_tier_room(total_hm, ram_res, pin, extra_headroom), lend_cap));
            if (bytes > budget) {
                basalt::log::warn("basalt", "FileExpertSource: proceeding with forced resident complement %.2f GiB over "
                                     "estimated total-room %.2f GiB",
                             (double) bytes / 1073741824.0, (double) budget / 1073741824.0);
                budget = bytes;
            }
        }
        const uint64_t required_spares = (budget_bytes == 0 || synthesized_budget) ? spare_bytes : 0;
        if (bytes > budget || required_spares > budget - bytes) {
            const uint64_t eff_headroom = platform::effective_ram_reserve(hm, ram_res, pin) + extra_headroom;
            char message[320];
            std::snprintf(message, sizeof message,
                          "FileExpertSource: resident complement %.2f GiB and %.2f GiB of required swap places "
                          "exceed %s RAM (%.2f GiB) minus the %.0f GiB safety headroom",
                          (double) bytes / 1073741824.0, (double) required_spares / 1073741824.0,
                          pin ? "pinnable" : "available",
                          (double) physical / 1073741824.0,
                          (double) eff_headroom / 1073741824.0);
            if (explicit_budget == 0 && !SharedRamRegion::env_group().empty()) {
                // a canonical attacher reuses the owner's region and needs no local room or spare
                // places: defer the failure until the shared open has been tried (enforced below)
                room_short = true;
                room_err = message;
                basalt::log::warn("basalt", "%s; deferring until the shared complement is tried", message);
            } else {
                err = message;
                return false;
            }
        }
    }
    // The prompt path's lend region: its slots' experts are streamed from here during a prompt and copied back into
    // their slots after it, so the ones that fit next to the free places are kept here too (from the last slot down:
    // a short prompt lends only the last few).  The rest keep the mapped-file fallback.
    int64_t keep_from = n_slots;
    int64_t quota_reserved = 0;   // prompt-lend experts left unbacked as eligible promotion victims (victim_quota)
    int64_t backed_suffix = -1;   // actual backed primaries in the suffix (quota path only; -1 = slot count)
    int64_t quota_hi = 0;         // highest reserved slot + 1 (the reclaim floor when the quota is active)
    if (lend) {
        const int64_t prompt_lo = prompt_lend_from >= 0 ? prompt_lend_from : lend_from_slot;
        const int64_t prompt_hi = prompt_lend_hi >= 0 ? prompt_lend_hi : n_slots;
        bool spares_fit = false;
        keep_from = detail::choose_resident_room(slot_bytes, bytes, budget, lend_from_slot, spare_bytes, spares_fit);
        if (keep_from < 0) keep_from = n_slots;
        std::vector<char> reserved(primary_gpu_pairs.size(), 0);
        if (victim_quota != nullptr && keep_from < n_slots) {
            // Reserve before charging: select from the first keep_from, drop the reserved slots from the
            // charge and re-choose, so the freed bytes back more of the suffix; then select finally.
            std::vector<char> pre(primary_gpu_pairs.size(), 0);
            detail::select_victim_reserve(primary_gpu_pairs, pair_slot, *victim_quota,
                                          std::max(keep_from, prompt_lo), prompt_hi, pre);
            bool any_pre = false;
            for (char r : pre) any_pre = any_pre || r;
            if (any_pre) {
                std::vector<uint64_t> charged = slot_bytes;
                for (size_t i = 0; i < pre.size(); ++i)
                    if (pre[i] && pair_slot[i] >= 0 && pair_slot[i] < (int64_t) charged.size())
                        charged[(size_t) pair_slot[i]] = 0;
                bool spares_fit2 = false;
                const int64_t keep2 = detail::choose_resident_room(charged, bytes, budget, lend_from_slot,
                                                                   spare_bytes, spares_fit2);
                if (keep2 >= 0) keep_from = keep2;
            }
            quota_reserved = detail::select_victim_reserve(primary_gpu_pairs, pair_slot, *victim_quota,
                                                           std::max(keep_from, prompt_lo), prompt_hi, reserved);
            if (quota_reserved > 0)
                basalt::log::info("basalt", "FileExpertSource: victim quota leaves %lld prompt-lend experts "
                                             "unbacked as eligible promotion victims",
                                  (long long) quota_reserved);
        }
        if (keep_from < n_slots) {
            std::vector<std::pair<int32_t, int32_t>> core;
            core.reserve(primary_gpu_pairs.size());
            if (victim_quota != nullptr) backed_suffix = 0;
            if (victim_quota != nullptr)
                complement_reserved_.assign((size_t) n_layers_ * (size_t) n_expert_, 0);
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i) {
                if (reserved[i]) {
                    quota_hi = std::max(quota_hi, (int64_t) pair_slot[i] + 1);
                    complement_reserved_[(size_t) primary_gpu_pairs[i].first * (size_t) n_expert_ +
                                         primary_gpu_pairs[i].second] = 1;
                }
                if (pair_slot[i] < keep_from || reserved[i]) core.push_back(primary_gpu_pairs[i]);
                else if (backed_suffix >= 0) ++backed_suffix;
            }
            if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_strides, core,
                                                    additional_gpu_pairs, offsets, bytes, err, plan_expert_strides)) return false;
        }
    }

    const std::string share_group = SharedRamRegion::env_group();
    uint64_t spare_at = bytes;
    // Preserve the private spare inventory for a packed fallback, but only when the spares fit the
    // budget beside the packed experts (the private plan's own condition below); restored spares
    // without their bytes in the region would sit outside the arena bounds.
    const bool packed_spares_fit = bytes > 0 && bytes + spare_bytes <= budget;
    const std::vector<std::pair<uint64_t, int64_t>> packed_spare_sizes =
        packed_spares_fit ? spare_sizes : std::vector<std::pair<uint64_t, int64_t>>();
    const uint64_t packed_spare_bytes = packed_spares_fit ? spare_bytes : 0;

    // Eligibility: packed sharing keeps the narrowing (explicit budget, no spares/exchanges requested);
    // canonical sharing (no explicit budget) backs every expert, so adaptive swaps need no spare place.
    // A lend-only plan (packed bytes 0) is eligible too: an attacher's lend backing then costs no
    // local RAM, and an owner is still held to the budget by the over-budget fallback below.
    const bool want_adaptive = spares_want_ > 0 || xstage_cap_ > 0;
    bool shared_canonical = !share_group.empty() &&
                            (bytes > 0 || lend || empty_deferred || lend_requested) &&
                            explicit_budget == 0;  // cleared by the fallbacks below
    const bool share_packed =
        !share_group.empty() && bytes > 0 && explicit_budget != 0 && !want_adaptive;
    const bool sharing = shared_canonical || share_packed;

    // arena_kind_ is settled after the shared attempt below (at the arena log line), so a failed
    // plan never reports a shared kind it did not establish.

    if (sharing) {
        // Keep the shared cache complement 100% immutable read-only across pool replicas.
        spare_sizes.clear();
    } else if (bytes == 0 || bytes + spare_bytes > budget) {   // no room: an evicted expert has nowhere to go
        if (spares_want_ > 0 && bytes > 0)
            basalt::log::warn("basalt", "FileExpertSource: the adaptive swaps have no free place: the %.2f GiB of experts "
                                        "leave no room in the RAM budget for the %.2f GiB of places",
                         (double) bytes / 1073741824.0, (double) spare_bytes / 1073741824.0);
        spare_sizes.clear();
    } else bytes += spare_bytes;

    // Canonical layout (no explicit budget): the shared region holds every expert at its layout offset,
    // so the offset table resolves core experts too and swaps find their backing there. Replicas with
    // different GPU tiers fingerprint one region; the owner populates every expert.
    std::vector<uint64_t> canonical;
    uint64_t region_bytes = bytes;
    const std::vector<uint64_t> packed_offsets = shared_canonical ? offsets : std::vector<uint64_t>();
    const uint64_t packed_bytes = bytes;   // restored if the shared region cannot be used (see below)
    if (shared_canonical) {
        canonical.reserve(offsets.size());
        uint64_t at = 0;
        for (int64_t layer = 0; layer < n_layers_; ++layer)
            for (int64_t expert = 0; expert < n_expert_; ++expert) {
                canonical.push_back(at);
                const uint64_t stride_bytes = size_at(layer, expert);
                if (at > std::numeric_limits<uint64_t>::max() - stride_bytes) {
                    err = "FileExpertSource: canonical complement size overflows";
                    return false;
                }
                at += stride_bytes;
            }
        region_bytes = at;
        // Populate offsets for ALL experts in the shared region, not just the packed complement.
        // This allows the swapper to find canonical copies of GPU-only experts, enabling adaptive swaps
        // to work with shared canonical layout.
        for (size_t i = 0; i < offsets.size(); ++i)
            offsets[i] = canonical[i];
        spare_at = region_bytes;
    }

    // The experts the GPU cache was filled from sit in the file cache and the mapping; give them back first when memory
    // is tight or the range is small, so the arena below does not have to reclaim them while the drive is being read.
    // Sized by the region about to be read into (the whole canonical region, not only the packed subset).
    if (region_bytes > 0) {
        (void) basalt::platform::drop_mapped_view(base_, mapped_bytes_, 0, mapped_bytes_);
        if (!should_keep_page_cache(mapped_bytes_, region_bytes))
            basalt::platform::advise_dontneed(file_ ? file_->fd() : -1, file_off_, mapped_bytes_);
    }

    // The copy is allocated here and given its pages by the reads that fill it; it is pinned once they have landed
    // (pin_landed_complement), so the RAM it holds grows with the pass instead of being held for the whole of it.
    complement_shared_.close();
    RamAllocation allocation;
    void* arena = nullptr;
    const uint8_t* host = nullptr;
    bool register_arena = false;   ///< ordinary memory registered with the driver after its reads
    bool attached_shared = false;
    std::string note;
    // One alignment for both arena paths, so one call releases it whichever way it was chosen.
    constexpr size_t kArenaAlign = 2ull << 20;
    auto release = [&]() {   // nothing is pinned or locked before the reads
        if (arena == nullptr) return;
        if (complement_shared_.valid()) complement_shared_.close();
        else if (allocation.data()) allocation.reset();
        else basalt::platform::free_aligned(arena);
        arena = nullptr;
    };
    // Open (or attach to) a shared region of `region` bytes under `fingerprint`; on success the
    // arena fields point at it. Used for the first attempt and for the packed retry below.
    // Open (or attach to) a shared region of `region` bytes under `fingerprint`; on success the
    // arena fields point at it. Used for the first attempt and for the packed retry below.
    auto try_shared = [&](uint64_t region, uint64_t fingerprint) -> bool {
        const std::string key = SharedRamRegion::make_key(share_group, "exp", fingerprint);
        if (!complement_shared_.open(key, ram_padded(region), "cache complement")) {
            basalt::log::warn("basalt",
                              "FileExpertSource: shared RAM cache complement unavailable (%llu bytes, key=%s); falling back to private RAM",
                              (unsigned long long) region, key.c_str());
            return false;
        }
        arena = complement_shared_.data();
        host = static_cast<const uint8_t*>(arena);
        register_arena = pin;
        attached_shared = !complement_shared_.is_owner();
        if (attached_shared) {
            basalt::log::info("basalt",
                              "FileExpertSource: attached to shared RAM cache complement (%.2f GiB, %llu bytes, key=%s), skipping duplicate read",
                              (double) region / 1073741824.0, (unsigned long long) region, key.c_str());
        } else {
            basalt::log::info("basalt",
                              "FileExpertSource: created shared RAM cache complement (%.2f GiB, %llu bytes, key=%s, %s)",
                              (double) region / 1073741824.0, (unsigned long long) region, key.c_str(),
                              pin ? "page-locked" : "pageable resident");
        }
        return true;
    };
    std::string identity;
    if ((bytes > 0 || shared_canonical) && sharing && file_->identity(identity)) {
        uint64_t fingerprint = shared_canonical
                                   ? complement_fingerprint(path_, identity, file_off_, region_bytes, canonical)
                                   : complement_fingerprint(path_, identity, file_off_, bytes, offsets);
        if (shared_canonical) {
            // canonical strides can coincide for different exact blob sizes/extents: hash those too, so an
            // attacher never accepts an owner's region laid out for different source bytes
            for (int64_t layer = 0; layer < n_layers_; ++layer)
                for (int64_t expert = 0; expert < n_expert_; ++expert) {
                    uint64_t extent_off = blob_off_at(layer, expert), extent_bytes = blob_bytes_at(layer, expert);
                    fingerprint = fnv1a64(reinterpret_cast<const uint8_t*>(&extent_off), sizeof(extent_off), fingerprint);
                    fingerprint = fnv1a64(reinterpret_cast<const uint8_t*>(&extent_bytes), sizeof(extent_bytes), fingerprint);
                }
        }
        if (!try_shared(region_bytes, fingerprint) && !shared_canonical)
            arena_kind_ = ArenaKind::PrivatePacked;  // the private allocation below
    }
    // Restore the packed plan after a canonical failure so the fallback keeps its packed footprint
    // and read set instead of the full canonical region. With adaptive swaps off, first retry the
    // packed plan as shared: identical replicas then keep one packed region between them instead
    // of a private copy each when the canonical arena cannot be opened or does not fit the budget.
    auto restore_packed = [&]() {
        offsets = packed_offsets;
        region_bytes = packed_bytes + packed_spare_bytes;
        spare_at = packed_bytes;
        spare_sizes = packed_spare_sizes;  // restore spare inventory for adaptive swaps
        if (!want_adaptive && packed_bytes > 0 && packed_bytes <= budget &&
            try_shared(packed_bytes, complement_fingerprint(path_, identity, file_off_, packed_bytes, packed_offsets))) {
            arena_kind_ = ArenaKind::SharedPacked;
            region_bytes = packed_bytes;
            spare_sizes.clear();  // a shared packed region is immutable: no mutable spare places
            shared_canonical = false;
            return;
        }
        arena_kind_ = ArenaKind::PrivatePacked;
        shared_canonical = false;
    };
    if (shared_canonical && !complement_shared_.valid()) {
        // shared open failed: restore the packed plan (shared when adaptive swaps are off, above)
        restore_packed();
    } else if (shared_canonical && complement_shared_.is_owner() && region_bytes > budget) {
        // the owner would populate the whole canonical region: hold it to the same resident budget the
        // packed plan passed above (an attacher reuses pages the owner already paid for and is exempt)
        basalt::log::warn("basalt",
                          "FileExpertSource: canonical shared complement %.2f GiB exceeds the resident budget %.2f GiB; "
                          "falling back to the packed complement",
                          (double) region_bytes / 1073741824.0, (double) budget / 1073741824.0);
        complement_shared_.close();
        arena = nullptr;
        host = nullptr;
        register_arena = false;
        attached_shared = false;
        restore_packed();
    }
    arena_kind_ = shared_canonical && complement_shared_.valid() ? ArenaKind::SharedCanonical
                : complement_shared_.valid()                      ? ArenaKind::SharedPacked
                                                                    : ArenaKind::PrivatePacked;
    basalt::log::info("basalt", "FileExpertSource: cache complement arena: %s",
                      arena_kind_ == ArenaKind::SharedCanonical ? "shared canonical"
                      : arena_kind_ == ArenaKind::SharedPacked    ? "shared packed"
                                                                  : "private packed");
    if (room_short && !complement_shared_.valid()) {   // no shared region to reuse: the deferred size check fails now
        err = room_err;
        release();
        return false;
    }
    if (bytes > 0 && arena == nullptr) {
        basalt::log::info("basalt", "FileExpertSource: allocating %.2f GiB %s cache complement",
                     (double) region_bytes / 1073741824.0, pin ? "page-locked" : "pageable resident");
        if (pin) {
            // Allocation-backed pins need no portable registration. Ordinary spans are registered after the read.
            const bool huge = !pin_reaches_cma(region_bytes);
            if (!huge)
                basalt::log::info("basalt", "FileExpertSource: the complement reaches into the CMA pageblocks: base "
                                            "pages, so its pin moves no huge page");
            // The cache already fills the card: the limit on host VMM counts its slots as free.
            const uint64_t card_slots = (uint64_t) cache.mapped_bytes();
            if (allocation.allocate(region_bytes, true, huge, complement_all_devices_, nullptr, card_slots)) arena = allocation.data();
            if (arena != nullptr) {
                register_arena = true;
            } else {
                note = "no aligned memory for registration";
            }
        }
        if (arena == nullptr) {
            arena = basalt::platform::alloc_aligned((size_t) region_bytes, kArenaAlign);
            if (arena == nullptr) {
                err = "FileExpertSource: pageable resident complement allocation failed";
                return false;
            }
        }
        host = (const uint8_t*) arena;
    }

    const double alloc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - pin_t0).count();
    if (shared_canonical && !attached_shared) {
        // the canonical owner queues every expert (see the read loop below): validate its whole read set
        for (int64_t layer = 0; layer < n_layers_; ++layer)
            for (int64_t expert = 0; expert < n_expert_; ++expert) {
                const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
                const uint64_t blob_bytes = blob_bytes_at(layer, expert);
                if (canonical[index] > region_bytes || blob_bytes > region_bytes - canonical[index]) {
                    err = "FileExpertSource: canonical complement destination out of bounds while building the cache complement";
                    release();
                    return false;
                }
            }
    }
    for (int64_t layer = 0; layer < n_layers_; ++layer)
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            if (offsets[index] == kNoComplement) continue;
            const uint64_t blob_bytes = blob_bytes_at(layer, expert);
            if (offsets[index] > region_bytes || blob_bytes > region_bytes - offsets[index] ||
                (blob_bytes > 0 && mapped_blob(layer, expert) == nullptr)) {
                err = "FileExpertSource: invalid blob bounds while building the cache complement";
                release();
                return false;
            }
        }
    std::vector<uint64_t> bounds;   // where a registration the driver refuses whole may be cut: blob starts
    if (register_arena && !allocation.allocation_pinned()) {
        std::vector<uint64_t> starts;
        if (shared_canonical) starts = canonical;   // every expert is a registration cut in the canonical region
        else for (uint64_t off : offsets) if (off != kNoComplement) starts.push_back(off);
        uint64_t at = spare_at;
        for (const auto& [blob, count] : spare_sizes)
            for (int64_t i = 0; i < count; ++i, at += stride(blob)) starts.push_back(at);
        bounds = ram_pin_slices(std::move(starts), ram_padded(region_bytes), alignment, 1ull << 30);
    }
    // Experts are read straight into the arena with unbuffered reads, so the file cache neither copies them nor
    // evicts anything; ranges that are not block-aligned, or a file system without unbuffered reads, take the mapped copy.
    // Every placed expert counts its bytes — the copy lands beside the card's own copy of the same range; experts left
    // on the file are not placed at all.
    uint64_t read_bytes = 0;
    if (!attached_shared) {
        const int load_file = load_plan.file(path_, file_);
        for (int64_t layer = 0; layer < n_layers_; ++layer)
            for (int64_t expert = 0; expert < n_expert_; ++expert) {
                const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
                // the canonical owner populates every expert: a sibling whose core differs backs experts
                // this replica keeps GPU-only, and their bytes must already be in the shared region
                if (!shared_canonical && offsets[index] == kNoComplement) continue;
                LoadItem it;
                it.file = load_file;
                it.off = file_off_ + blob_off_at(layer, expert);
                it.bytes = blob_bytes_at(layer, expert);
                it.host = (uint8_t*) host + (shared_canonical ? canonical[index] : offsets[index]);
                it.count = it.bytes;
                read_bytes += it.bytes;
                load_plan.add(it);
            }
    }
    // Canonical sharing backs the additional-GPU experts too, so the finish report counts none as file-read.
    pending_complement_ = PendingComplement{0, false, note, pin_t0, alloc_s, read_bytes, lend, n_slots, lend_from_slot,
                                            (shared_canonical && complement_shared_.valid()) ? size_t{0} : additional_gpu_pairs.size(),
                                            arena != nullptr && pin, register_arena, std::move(bounds)};
    load_plan.after_reads([this](std::string&) {
        if (complement_shared_.valid() && complement_shared_.is_owner()) complement_shared_.mark_ready();
        pin_landed_complement();
        return true;
    });
    complement_arena_ = arena;
    complement_allocation_ = std::move(allocation);
    complement_host_ = host;
    complement_device_ = nullptr;
    complement_slice_at_.clear();
    complement_slice_dev_.clear();
    complement_bytes_ = region_bytes;
    canonical_offsets_ = (shared_canonical && complement_shared_.valid())
                             ? offsets
                             : std::vector<uint64_t>{};
    complement_offsets_ = std::move(offsets);
    complement_pinned_ = false;
    complement_pin_limit_ = 0;
    complement_partial_ = false;
    complement_locked_ = 0;
    complement_lock_off_ = 0;
    // Canonical sharing backs every lendable slot, whatever the packed plan kept; a fallback keeps the packed counts.
    // Budget ranking may have cleared lend_from_slot: the requested range still counts when canonical backs it.
    // Logical mode (canonical with adaptive swaps): lent/quota policy values keep the packed plan's,
    // matching a private replica; only the physical backing is canonical (shadow built below).
    // A deferred-room plan (room_short) keeps the legacy canonical policy instead: the private
    // retry under RAM pressure settles a different packed plan than this attach snapshot took.
    bool logical = shared_canonical && complement_shared_.valid() && spares_want_ > 0 && !room_short;
    if (logical) {
        std::free(logi_scratch_);
        logi_scratch_ = nullptr;
        uint64_t scratch_bytes = 0;
        for (const uint64_t b : layer_blob_bytes_) scratch_bytes = std::max(scratch_bytes, b);
        logi_scratch_ = scratch_bytes ? (uint8_t*) std::malloc((size_t) scratch_bytes) : nullptr;
        if (logi_scratch_ == nullptr) logical = false;   // no scratch for logical copy-backs: canonical behavior
    }
    complement_lent_slots_ = shared_canonical && complement_shared_.valid() && !logical
                                 ? (lend ? n_slots - lend_from_slot
                                         : (lend_requested ? n_slots - lend_from_requested : 0))
                                 : (lend ? (backed_suffix >= 0 ? backed_suffix : n_slots - keep_from) : 0);
    // Canonical sharing backs every lendable slot, so a packed-plan victim quota no longer applies:
    // nothing it reserved is left unbacked (the quota floor and the reserved marks go with it).
    // Logical mode keeps the packed quota for policy, as a private replica would.
    const bool canonical_backed = shared_canonical && complement_shared_.valid() && !logical;
    complement_quota_reserved_ = canonical_backed ? 0 : quota_reserved;
    complement_quota_hi_ = canonical_backed ? 0 : quota_hi;
    complement_backed_top_ = complement_quota_reserved_ > 0 ? n_slots - quota_hi : complement_lent_slots_;
    if (canonical_backed) complement_reserved_.clear();
    logical_mode_ = logical;
    if (logical) {
        logi_off_.assign((size_t) n_layers_ * (size_t) n_expert_, 0);
        logi_free_.clear();
        logi_cap_.clear();
        logi_home_region_.clear();
        logi_home_off_.clear();
        logi_next_id_ = 1;
        for (size_t i = 0; i < packed_offsets.size() && i < logi_off_.size(); ++i)
            if (packed_offsets[i] != kNoComplement) logi_off_[i] = logi_next_id_++;
        for (const auto& [b, n] : packed_spare_sizes)
            for (int64_t i = 0; i < n; ++i) logi_free_.emplace_back(logi_next_id_++, b);
    }
    spare_free_.clear();
    spare_cap_.clear();
    {
        uint64_t at = spare_at;
        for (const auto& [b, n] : spare_sizes)
            for (int64_t i = 0; i < n; ++i, at += stride(b)) spare_free_.emplace_back(at, b);
        if (!spare_sizes.empty())
            basalt::log::info("basalt", "FileExpertSource: %lld free places for the adaptive swaps (%zu blob sizes, %.0f MiB)",
                         (long long) spare_free_.size(), spare_sizes.size(), (double) (at - spare_at) / 1048576.0);
    }
    complement_ready_ = true;
    return true;
}

void FileExpertSource::pin_landed_complement() {
    PendingComplement& pc = pending_complement_;
    if (!pc.pin_after_reads) return;
    pc.pin_after_reads = false;
    void* arena = complement_arena_;
    const uint64_t bytes = complement_bytes_;
    const uint8_t* device = nullptr;
    uint64_t partial_pin = 0, locked = 0, lock_off = 0;
    std::vector<uint64_t> slice_at;
    std::vector<const uint8_t*> slice_dev;
    std::string& note = pc.note;
    const auto reg_t0 = std::chrono::steady_clock::now();
    if (pc.register_arena) {
        // The private complement pins slice-first: a single whole-range registration of a multi-GiB arena can
        // stall inside the driver under memory pressure, while the ~1 GiB slices in pc.bounds progress one by
        // one. The shared arena keeps the whole-range attempt.
        RamPin rp = complement_shared_.valid()
                        ? pin_ram(arena, complement_shared_.capacity(), bytes, pc.bounds, /*mapped=*/true, &device)
                        : pin_ram(complement_allocation_, pc.bounds, /*mapped=*/true, &device, /*slice_first=*/true);
        if (rp.allocation_backed) {
            partial_pin = bytes;
            note = "CUDA-pinned through host VMM";
        } else {
            partial_pin = std::min(bytes, rp.registered_bytes);
            lock_off = rp.lock_off;
            locked = rp.locked_bytes;
            slice_at = std::move(rp.slice_starts);
            slice_dev = std::move(rp.slice_devices);
            if (rp.sliced || rp.capped) {
                note = "registered " + std::to_string(partial_pin >> 20) + " MiB in " +
                       std::to_string(slice_at.size()) + " ranges";
                if (rp.capped) note += "; " + rp.cap_why;
                if (!rp.refused.empty()) note += "; CUDA registration refused (" + rp.refused + ")";
            } else if (device != nullptr) {
                note = "page-locked and mapped";
            } else {
                note = "page-locking refused (" + rp.refused + ")";
            }
            if (!rp.lock_note.empty()) note += "; " + rp.lock_note;
        }
    } else {
        // no memory the driver could register: the copy is locked in the working set instead
        const basalt::platform::LockResult lr = basalt::platform::lock_resident((uint8_t*) arena, bytes);
        locked = lr.locked_bytes;
        note += (note.empty() ? "" : "; ") + lr.note;
    }
    pc.register_arena = false;
    pc.reg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - reg_t0).count();
    complement_device_ = device;
    complement_slice_at_ = std::move(slice_at);
    complement_slice_dev_ = std::move(slice_dev);
    complement_pinned_ = partial_pin > 0 && bytes > 0;
    complement_pin_limit_ = partial_pin;
    complement_partial_ = partial_pin > 0;
    complement_locked_ = locked;
    complement_lock_off_ = lock_off;
}

uint64_t FileExpertSource::pin_pending() const {
    const PendingComplement& pc = pending_complement_;
    if (!pc.pin_after_reads || !pc.register_arena) return 0;
    if (complement_shared_.valid()) return complement_shared_.capacity();
    return complement_allocation_.needs_registration() ? complement_allocation_.capacity() : 0;
}

void FileExpertSource::release_complement() {
    if (complement_arena_ == nullptr) return;
    if (complement_allocation_.allocation_pinned()) complement_allocation_.reset();
    else if (pending_complement_.pinned_ok) (void) cudaFreeHost(complement_arena_);
    else {
        if (complement_pin_limit_ > 0) {   // registered after the reads
            if (complement_slice_at_.empty()) (void) cudaHostUnregister(complement_arena_);
            else for (uint64_t off : complement_slice_at_) (void) cudaHostUnregister((uint8_t*) complement_arena_ + off);
        }
        if (complement_locked_ > 0) basalt::platform::unlock_resident((uint8_t*) complement_arena_ + complement_lock_off_, complement_locked_);
        if (complement_shared_.valid()) complement_shared_.close();
        else if (complement_allocation_.data()) complement_allocation_.reset();
        else basalt::platform::free_aligned(complement_arena_);
    }
    complement_arena_ = nullptr;
    complement_host_ = nullptr;
    complement_ready_ = false;
}

bool FileExpertSource::finish_complement(bool unbuffered, std::string& err) {
    err.clear();
    const PendingComplement& pc = pending_complement_;
    const std::string& note = pc.note;
    const bool lend = pc.lend;
    const int64_t n_slots = pc.n_slots, lend_from_slot = pc.lend_from_slot;
    if (!unbuffered && !should_keep_page_cache(mapped_bytes_))
        basalt::platform::advise_dontneed(file_ ? file_->fd() : -1, file_off_, mapped_bytes_);
    basalt::log::info("basalt", "FileExpertSource: cache complement: allocation %.1f s, registration %.1f s, %.2f GB read in "
                 "the start's pass (%s)", pc.alloc_s, pc.reg_s, (double) pc.read_bytes / 1e9, unbuffered ? "unbuffered" : "buffered");
    // Refilling a lent slot reads its expert through the view again, except where the complement backs it (canonical backs every expert).
    basalt::platform::ram_guard_reclaim_view(base_, mapped_bytes_);
    basalt::log::info("basalt", "FileExpertSource: %s cache complement ready: resident %.2f GiB, pinned %.2f GiB in %.0f s%s%s",
                 complement_pinned_ ? "mapped pinned" : complement_locked_ ? "locked resident" : "pageable resident",
                 (double) resident_bytes() / 1073741824.0, (double) pinned_bytes() / 1073741824.0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - pc.pin_t0).count(),
                 note.empty() ? "" : "; ", note.c_str());
    if (lend) {
        std::string why;
        if (complement_lent_slots_ < n_slots - lend_from_slot)
            why = complement_quota_reserved_ > 0
                      ? " (the others are read from the file when lent; " +
                            std::to_string(complement_quota_reserved_) + " left unbacked by the victim quota)"
                      : " (the others are read from the file when lent: not enough RAM for them)";
        basalt::log::info("basalt", "FileExpertSource: %lld of the prompt path's %lld lendable slots keep their experts in RAM "
                             "too%s", (long long) complement_lent_slots_, (long long) (n_slots - lend_from_slot),
                          why.c_str());
    }
    if (pc.additional_gpu > 0) {
        basalt::log::info("basalt", "FileExpertSource: %zu experts held only by another GPU are not kept here (read from the "
                             "file when needed)",
                     pc.additional_gpu);
    }
    return true;
}

void FileExpertSource::repin_join() {
    for (auto& t : pin_threads_) t.join();
    pin_threads_.clear();
}

// Each range registered by itself: the whole arena (as loaded), or the ranges of an earlier WAKE.
void FileExpertSource::unregister_complement() {
    if (complement_allocation_.allocation_pinned()) return;
    if (complement_arena_ == nullptr) return;
    if (pin_units_.size() >= 2 && pin_state_) {
        for (size_t i = 0; i + 1 < pin_units_.size(); ++i)
            if (pin_state_[i].load(std::memory_order_acquire) == 1)
                (void) cudaHostUnregister((uint8_t*) complement_arena_ + pin_units_[i]);
        (void) cudaGetLastError();
        return;
    }
    if (unpinned_) return;
    if (!complement_slice_at_.empty()) {
        for (uint64_t off : complement_slice_at_) (void) cudaHostUnregister((uint8_t*) complement_arena_ + off);
    } else {
        (void) cudaHostUnregister(complement_arena_);
    }
    (void) cudaGetLastError();
}

bool FileExpertSource::unpin_complement(std::string& err) {
    if (complement_allocation_.allocation_pinned()) {
        err = "host VMM keeps the expert RAM pinned";
        return false;
    }
    if (unpinned_) {
        repin_join();
        unregister_complement();
        pin_units_.clear();
        pin_state_.reset();
        return true;
    }
    if (!complement_ready_ || complement_arena_ == nullptr || !complement_partial_ ||
        complement_pin_limit_ != complement_bytes_ || complement_device_ == nullptr ||
        complement_device_ != complement_host_) {
        err = "the RAM copy is not one registered range read at its host addresses";
        return false;
    }
    for (size_t i = 0; i < complement_slice_at_.size(); ++i)
        if (complement_slice_dev_[i] != complement_host_ + complement_slice_at_[i]) {
            err = "the RAM copy is not registered at its host addresses";
            return false;
        }
    repin_join();
    unregister_complement();
    unpinned_ = true;
    pin_units_.clear();   // laid out again at the next WAKE (adaptive swaps may have moved blobs since)
    pin_state_.reset();
    return true;
}

void FileExpertSource::repin_start(int threads) {
    if (!unpinned_ || !pin_threads_.empty() || complement_arena_ == nullptr || complement_bytes_ == 0) return;
    // A failed wake may still have had outstanding peer copies. A later retry runs after those copies are done.
    if (pin_state_) {
        unregister_complement();
        pin_state_.reset();
        pin_units_.clear();
    }
    if (pin_units_.empty()) {
        // the ranges end where a blob starts on a page boundary, about 1 GiB apart (a blob never spans two ranges,
        // so every copy from one stays a copy from registered memory); the last one ends where the load registered
        const uint64_t page = std::max<uint64_t>(1, platform::system_page_size());
        constexpr uint64_t kUnit = 1ull << 30, kHuge = 2ull << 20;
        const uint64_t end_align = std::max<uint64_t>(kHuge, page);
        if (complement_bytes_ > std::numeric_limits<uint64_t>::max() - (end_align - 1)) return;
        const uint64_t end = (complement_bytes_ + end_align - 1) / end_align * end_align;
        std::vector<uint64_t> starts;
        for (uint64_t off : complement_offsets_)
            if (off != kNoComplement && off < complement_bytes_ && off % page == 0) starts.push_back(off);
        std::sort(starts.begin(), starts.end());
        pin_units_.push_back(0);
        for (uint64_t s : starts)
            if (s >= pin_units_.back() + kUnit) pin_units_.push_back(s);
        pin_units_.push_back(end);
    }
    const size_t n = pin_units_.size() - 1;
    pin_state_.reset(new std::atomic<int>[n]);
    for (size_t i = 0; i < n; ++i) pin_state_[i].store(0);
    pin_next_.store(0);
    for (int t = 0; t < std::max(1, threads); ++t)
        pin_threads_.emplace_back([this, n] {
            for (;;) {
                const size_t i = pin_next_.fetch_add(1);
                if (i >= n) return;
                const cudaError_t e = cudaHostRegister((uint8_t*) complement_arena_ + pin_units_[i],
                                                       (size_t) (pin_units_[i + 1] - pin_units_[i]),
                                                       cudaHostRegisterPortable | cudaHostRegisterMapped);
                if (e != cudaSuccess) (void) cudaGetLastError();
                pin_state_[i].store(e == cudaSuccess ? 1 : 2, std::memory_order_release);
            }
        });
}

bool FileExpertSource::repin_wait(const void* p, uint64_t n) const {
    if (!unpinned_) return true;
    const uint8_t* base = (const uint8_t*) complement_arena_;
    const uint8_t* q = (const uint8_t*) p;
    if (q < base || q >= base + complement_bytes_) return true;   // not in the copy (a RAM home)
    if (!pin_state_ || pin_units_.size() < 2) return false;
    const uint64_t lo = (uint64_t) (q - base), hi = std::min<uint64_t>(lo + n, pin_units_.back());
    size_t i = (size_t) (std::upper_bound(pin_units_.begin(), pin_units_.end(), lo) - pin_units_.begin()) - 1;
    for (; i + 1 < pin_units_.size() && pin_units_[i] < hi; ++i) {
        int s;
        while ((s = pin_state_[i].load(std::memory_order_acquire)) == 0) std::this_thread::yield();
        if (s != 1) return false;
    }
    return true;
}

bool FileExpertSource::repin_finish(std::string& err) {
    if (!unpinned_) return true;
    repin_join();
    if (!pin_state_ || pin_units_.size() < 2) { err = "the RAM copy was not registered again"; return false; }
    for (size_t i = 0; i + 1 < pin_units_.size(); ++i)
        if (pin_state_[i].load(std::memory_order_acquire) != 1) {
            // Other cards may still be copying registered ranges. Retain them for unpin, close or a later retry.
            err = "the driver refused to register the RAM copy again";
            return false;
        }
    unpinned_ = false;
    return true;
}

}  // namespace basalt::core
