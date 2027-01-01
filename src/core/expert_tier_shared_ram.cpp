// src/core/expert_tier_shared_ram.cpp - the shared canonical RAM region of the routed-expert tier:
// probing and opening it for --gpu-mode pool replicas, and pinning it for this card.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/shared_memory.hpp"
#include "../kernels/cpu/sectors/async.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <thread>
#include <utility>

namespace basalt::core {

// The shared canonical RAM region: one read-only backing copy of every expert for --gpu-mode pool
// replicas, gated on the serve share token (BASALT_RAM_TABLE_SHARE) and a complete copies-only tier.
// The owner populates the region and applies the in-place transforms once before publishing readiness;
// attachers map the same region and register it for their own card. Canonical offsets (accumulated per
// layer) make the layout independent of each replica's VRAM placement. Any refusal here leaves the
// private tier path unchanged; a failure after the loader ran (owner never publishes) fails the start.
bool ExpertTier::shared_try_open(uint64_t host_room) {
    // The deferred rendezvous (owner populates after attacher maps) needs platform semantics not everywhere
    // available yet; where unsupported the private tier path below is unchanged.
    if (!platform::SharedMemoryRegion::deferred_rendezvous_supported()) return false;
    if (!s_.shared_ram_ok || !peers_.empty()) return false;
    if (s_.gpus.mode != program::GpuMode::One || s_.gpus.cards.size() > 1) return false;
    if ((s_.profile_layers > 0 && s_.profile_layers != n_layers_) || s_.mxfp4_sector_layers) return false;
    // Diagnostic placement controls are refused only where they would break the complete-RAM requirement:
    // a partial diag RAM tier leaves experts to the file, and a resident budget may cap below complete.
    // A complete diag RAM tier, a VRAM copies cap (diag or --expert-cache) and a frozen tier all pin the
    // placement without endangering completeness - they are exactly the controls a pinned-placement
    // validation run needs, so sharing stays available under them.
    if (s_.resident_budget != 0 || (s_.diag_tier_ram >= 0 && s_.diag_tier_ram < n_expert_)) return false;
    const std::string group = core::SharedRamRegion::env_group();
    if (group.empty()) return false;
    // Canonical layout: every layer starts on a 2 MiB boundary (registration rounds each layer's span up to
    // 2 MiB, so a padded start keeps neighbouring registrations apart whatever the layer's exact size is) and
    // its experts follow one another at their exact sizes: the same offsets in every replica, for uniform and
    // per-expert layers alike.
    uint64_t region = 0;
    for (int l = 0; l < n_layers_; ++l) region += core::ram_padded(layer_bytes(l));
    if (region == 0) return false;
    uint64_t fp = 1469598103934665603ull;
    const auto mix = [&](uint64_t v) { fp = core::fnv1a64((const uint8_t*) &v, sizeof(v), fp); };
    mix(3);  // representation version: canonical pack bytes, sparse-down transformed by the owner before ready
    mix((uint64_t) n_layers_);
    mix((uint64_t) n_expert_);
    mix(region);
    mix(any_per_expert() ? 1 : 0);
    for (int l = 0; l < n_layers_; ++l) {
        mix(layer_bytes(l));
        if (has_per_expert(l)) {
            const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
            for (int e = 0; e < n_expert_; ++e) {
                mix(blob_bytes_at(l, e));
                // v8 packs: the expert types pick the CPU kernels a replica runs; bind them beside the sizes.
                if ((int) el.expert_gu_type.size() > e) mix((uint64_t) (uint32_t) el.expert_gu_type[(size_t) e]);
                if ((int) el.expert_d_type.size() > e) mix((uint64_t) (uint32_t) el.expert_d_type[(size_t) e]);
            }
        }
    }
    mix(s_.sparse_down ? 1 : 0);
    // Bind the effective transformed representation, not only the requested flag: mix exactly the capability
    // gate init_sparse_down applies (avx512_novbmi or avx2) plus the geometry predicate, so two replicas whose
    // transforms would run differently can never attach to one region.
    mix((kernels::cpu::cpu_avx512_novbmi_ok() || kernels::cpu::cpu_avx2_ok()) ? 1 : 0);
    mix(kernels::cpu::mxfp4_sparse_down_fits(s_.n_embd, s_.n_ff) ? 1 : 0);
    mix((uint64_t) (uint32_t) s_.n_embd);
    mix((uint64_t) (uint32_t) s_.n_ff);
    // Bind the region to this pack file, not just its geometry: the platform file identity (device, inode,
    // size, timestamps), plus sampled expert bytes (first and middle expert of every layer) so a swapped file
    // with identical layout cannot attach. Sampled identity assumes the pack itself is immutable (M1).
    std::string identity;
    if (s_.fd < 0 || !platform::file_identity(s_.fd, identity)) return false;
    fp = core::fnv1a64(reinterpret_cast<const uint8_t*>(identity.data()), identity.size(), fp);
    for (int l = 0; l < n_layers_; ++l) {
        for (int e : {0, n_expert_ / 2}) {
            uint8_t buf[256];
            const uint64_t want = std::min<uint64_t>(sizeof(buf), blob_bytes_at(l, e));
            if (!platform::pread_all(s_.fd, buf, want, blob_off_at(l, e))) return false;
            fp = core::fnv1a64(buf, (size_t) want, fp);
        }
    }
    for (int l = 0; l < n_layers_; ++l) {
        mix(s_.layers[(size_t) l].offset);
        mix(s_.layers[(size_t) l].blob_bytes);
        mix((uint64_t) (uint32_t) s_.layers[(size_t) l].gu_type);
        mix((uint64_t) (uint32_t) s_.layers[(size_t) l].d_type);
        // The remaining format predicates init_sparse_down checks are functions of the spec fields mixed here
        // and above (types, dims, blob size) plus relu2/clamp, which set the gateless layout and down_off/tail:
        // bind those two floats by bit pattern so a layout disagreement cannot attach either.
        uint32_t relu2_bits = 0, clamp_bits = 0;
        std::memcpy(&relu2_bits, &s_.layers[(size_t) l].relu2, sizeof(relu2_bits));
        std::memcpy(&clamp_bits, &s_.layers[(size_t) l].clamp, sizeof(clamp_bits));
        mix(relu2_bits);
        mix(clamp_bits);
    }
    // Admission by role, inside open (H1/H2): the creator is charged the padded payload against host_room
    // (already carrying the pin-tracking haircut from ram_tier_room) BEFORE anything attachable is published,
    // so a refused owner fails this open and racing attachers fall back privately instead of committing to a
    // region that never publishes. An attacher is charged only its registration tracking, so sharing still
    // engages on a host too tight to create a second region - the saving is the point of the feature.
    const uint64_t padded = core::ram_padded(region);
    auto admit = [&](bool owner, uint64_t cap) {
        return owner ? cap <= host_room : core::pin_tracking_bytes(cap) <= host_room;
    };
    const std::string key = core::SharedRamRegion::make_key(group, "exp-tier", fp);
    if (!shared_ram_.open(key, padded, s_.name.c_str(), /*defer_attach=*/true, admit)) {
        basalt::log::warn(s_.area.c_str(),
                          "shared RAM expert tier: %.2f GiB region not admitted in %.2f GiB room, using a private tier",
                          (double) padded / 1073741824.0, (double) host_room / 1073741824.0);
        return false;
    }
    shared_layer_off_.assign((size_t) n_layers_, 0);
    uint64_t at = 0;
    for (int l = 0; l < n_layers_; ++l) {
        shared_layer_off_[(size_t) l] = at;
        at += core::ram_padded(layer_bytes(l));
    }
    shared_region_bytes_ = region;
    shared_held_ = true;
    shared_owner_ = shared_ram_.is_owner();
    basalt::log::info(s_.area.c_str(), "shared RAM expert tier: %s, %.2f GiB region, %d layers x %d experts",
                      shared_owner_ ? "owner" : "attacher", (double) region / 1073741824.0, n_layers_, n_expert_);
    return true;
}

// Register the shared region for this process's card (mapped registration of the shared mapping;
// consumers DMA from the host pointers, as the private tier's mapped=false spans do).
// Mirrors land_ram's private pinning: per-layer records, an unpinned warning, and the post-register
// device health check, because over-pinning can leave the CUDA runtime unusable.
bool ExpertTier::shared_pin(std::string& err) {
    std::vector<uint8_t*> spans((size_t) n_layers_, nullptr);
    std::vector<uint64_t> bytes((size_t) n_layers_, 0);
    for (int l = 0; l < n_layers_; ++l) {
        spans[(size_t) l] = ram_[(size_t) l];
        bytes[(size_t) l] = layer_bytes(l);
    }
    ram_pins_ = core::pin_ram_spans(spans, bytes, /*mapped=*/true);
    uint64_t registered = 0;
    int unpinned = 0, first_unpinned = -1;
    for (int l = 0; l < n_layers_; ++l) {
        registered += ram_pins_[(size_t) l].registered_bytes;
        if (ram_pins_[(size_t) l].registered_bytes == 0) {
            ++unpinned;
            if (first_unpinned < 0) first_unpinned = l;
        }
    }
    if (unpinned > 0)
        basalt::log::warn(s_.area.c_str(),
                          "shared RAM expert tier: %d of %d layers not pinned (first: layer %d, %.2f GiB registered), locked: %s, refused: %s",
                          unpinned, n_layers_, first_unpinned, (double) registered / 1073741824.0,
                          ram_pins_[(size_t) first_unpinned].lock_note.c_str(),
                          ram_pins_[(size_t) first_unpinned].refused.c_str());
    else
        basalt::log::info(s_.area.c_str(), "shared RAM expert tier: %.2f GiB registered for this card",
                          (double) registered / 1073741824.0);
    std::vector<int> cards{-1};
    std::string dead;
    if (!core::devices_allocate(cards, dead)) {
        err = s_.name + ": the device cannot allocate after pinning the shared RAM tier (" + dead +
              "); pin less with a smaller --resident-budget-gib";
        return false;
    }
    return true;
}

void ExpertTier::shared_probe(bool unified, int main_homes, int peer_slots, int ram_cap,
                              const platform::HostMemory& hm, uint64_t usable,
                              uint64_t ram_reserve, uint64_t plan_extra,
                              const std::function<int()>& ram_slots_for) {
    // Shared canonical RAM region (pool replicas): probed only once the placement is known complete
    // copies-only (the tentative plan above with forced full RAM), so a replica never publishes a
    // rendezvous it then rejects itself. Probe before the real placement commits so an attacher reuses
    // the owner's region instead of shrinking its cover to the RAM the owner already pinned. Any probe
    // refusal leaves the private planning below unchanged.
    if (!unified) {
        const core::policy::Homes tentative =
            core::policy::plan_homes(n_expert_, main_homes, peer_slots, n_expert_, ram_cap);
        if (tentative.main == 0 && tentative.peer == 0 && tentative.file == 0 && tentative.ram == n_expert_) {
            // Room against the machine's total RAM *and* against what is free right now: a replacement owner
            // after the first owner died must not mint a second region the box cannot hold (survivors keep the
            // first), so generations stay bounded by current availability, not by nameplate capacity. This is an
            // estimate from the snapshot at admission time - concurrent allocations can invalidate it before
            // population completes, so the bound holds in the ordinary case, not as a guarantee under pressure. Both
            // sides go through ram_tier_room (H2): the current side deducts the engine's own planned bytes
            // and the pinned haircut exactly as private planning does, instead of comparing against raw
            // usable RAM. Admission itself is enforced pre-open inside shared_try_open.
            const uint64_t shared_room = std::min(core::ram_tier_room(hm.capacity(platform::total_physical_memory()),
                                                                      ram_reserve, true, host_bytes_ + plan_extra),
                                                  core::ram_tier_room(usable, host_bytes_ + plan_extra, true));
            shared_try_open(shared_room);
        }
    }
    int ram_slots = ram_slots_for();
    if (shared_held_) ram_slots = n_expert_;
    homes_ = core::policy::plan_homes(n_expert_, main_homes, peer_slots, ram_slots, ram_cap);
    if (shared_held_ && !(homes_.main == 0 && homes_.peer == 0 && homes_.file == 0 && homes_.ram == n_expert_)) {
        // Sharing needs the complete copies-only placement; anything else (device homes, file spill) would
        // write back into RAM places. Close the region and re-plan privately with the locally budgeted
        // slots, so the fallback never inherits the forced full-RAM coverage above.
        basalt::log::warn(s_.area.c_str(),
                          "shared RAM expert tier: placement is not complete copies-only (main %d, peer %d, RAM %d, file %d), using a private tier",
                          homes_.main, homes_.peer, homes_.ram, homes_.file);
        shared_ram_.close();
        shared_held_ = false;
        shared_owner_ = false;
        ram_slots = ram_slots_for();
        homes_ = core::policy::plan_homes(n_expert_, main_homes, peer_slots, ram_slots, ram_cap);
    }
}

bool ExpertTier::load_shared_ram(core::LoadPlan& plan) {
    // Complete copies-only packing only: device homes, peer homes or file spill would write back into
    // RAM places, which the shared (immutable) region cannot take. Anything else closes the region and
    // falls through to the private tier with the placement already planned.
    if (homes_.main == 0 && homes_.peer == 0 && homes_.file == 0 && homes_.ram == n_expert_ && peers_.empty()) {
        cover_ = n_expert_;
        ram_.assign((size_t) n_layers_, nullptr);
        ram_idx_.assign((size_t) n_layers_ * (size_t) n_expert_, -1);
        last_miss_.assign((size_t) n_layers_ * (size_t) n_expert_, 0);        // lookup() derefs this unguarded
        for (int l = 0; l < n_layers_; ++l) {
            ram_[(size_t) l] = shared_ram_.data() + shared_layer_off_[(size_t) l];
            for (int e = 0; e < n_expert_; ++e)
                ram_idx_[(size_t) l * (size_t) n_expert_ + (size_t) e] = e;
        }
        // A per-expert layer's places take the experts' own sizes: every expert is in the region, so place e
        // is expert e and its offset is the cumulative size of the layer's experts (the canonical packing).
        place_off_.assign((size_t) n_layers_, {});
        for (int l = 0; l < n_layers_; ++l) {
            if (!has_per_expert(l)) continue;
            std::vector<uint64_t>& off = place_off_[(size_t) l];
            off.reserve((size_t) n_expert_ + 1);
            off.push_back(0);
            for (int e = 0; e < n_expert_; ++e) off.push_back(off.back() + blob_bytes_at(l, e));
        }
        ram_allocations_.resize((size_t) n_layers_);
        ram_queued_ = true;
        ram_t0_ = std::chrono::steady_clock::now();
        if (shared_owner_) {
            const int experts_file = plan.file_fd(s_.fd);
            if (file_mirror_.usable())   // the shared pool's fill streams off both disks too
                plan.set_mirror(experts_file, file_mirror_.fd(), file_mirror_.lo(), file_mirror_.hi(),
                                file_mirror_.extent());
            for (int l = 0; l < n_layers_; ++l)
                for (int e = 0; e < n_expert_; ++e)
                    plan.add({experts_file, blob_off_at(l, e), blob_bytes_at(l, e), nullptr, -1, ram_ptr(l, e)});
        }
        basalt::log::info(s_.area.c_str(), "shared RAM expert tier: %s, %d experts per layer in the shared region",
                          shared_owner_ ? "owner populates every expert" : "attacher maps every expert", n_expert_);
        return true;
    }
    basalt::log::warn(s_.area.c_str(),
                      "shared RAM expert tier: placement is not complete copies-only (main %d, peer %d, RAM %d, file %d), using a private tier",
                      homes_.main, homes_.peer, homes_.ram, homes_.file);
    shared_ram_.close();
    shared_held_ = false;
    shared_owner_ = false;
    return false;
}

bool ExpertTier::shared_await_landed(std::string& err) {
    // The owner has landed its reads (attach() transforms and publishes next); an attacher waits for
    // that publication here, before anything reads the region. Pinning is separate (shared_pin in
    // attach, after the transform), so the private pinning in land_ram does not run.
    if (!shared_owner_ && !shared_ram_.await_ready(s_.name.c_str())) {
        err = s_.name + ": the shared RAM expert tier owner did not publish";
        return false;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ram_t0_).count();
    basalt::log::info(s_.area.c_str(), "RAM expert tier %.1f GiB (%d of %d experts per layer) loaded in %.1f s (shared %s)",
                      (double) shared_region_bytes_ / 1073741824.0, cover_, n_expert_, s,
                      shared_owner_ ? "owner" : "attacher");
    return true;
}

bool ExpertTier::shared_attach_transforms(std::string& err) {
    // Shared mode excludes sector packing by construction (the probe refuses it): the region's bytes are
    // transformed exactly once, by the owner, before readiness reaches any attacher.
    if (shared_held_ && s_.mxfp4_sector_layers) {
        err = s_.name + ": MXFP4 sector packing is not available with a shared RAM expert tier";
        return false;
    }
    if (s_.mxfp4_sector_layers && !init_mxfp4_sectors(s_.mxfp4_sector_layers, err)) return false;
    if (!init_sparse_down(err, !(shared_held_ && !shared_owner_))) return false;
    if (shared_held_) {
        if (shared_owner_) shared_ram_.mark_ready();
        if (!shared_pin(err)) return false;
    }
    return true;
}

}  // namespace basalt::core
