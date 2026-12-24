// src/core/expert_tier_ram.cpp - the routed-expert tiers' RAM copies and route tables, the slot classes of a layer and
// the seeding of the base slots.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/profile_learning.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/core/region_copy.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/shared_memory.hpp"
#include "../kernels/cpu/sectors/async.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {

void ExpertTier::peer_bandwidths(int layer, double& main_gbps, double& peer_gbps) const {
    main_gbps = peer_gbps = 0.0;
    if (s_.gpus.cards.empty() || peers_.empty()) return;
    main_gbps = s_.gpus.cards[0].info.mem_gbps;
    auto card_gbps = [&](int pdev) -> double {
        for (size_t i = 1; i < s_.gpus.cards.size(); ++i)
            if (s_.gpus.cards[i].device == pdev) return s_.gpus.cards[i].info.mem_gbps;
        return 0.0;
    };
    if (split_.on()) {
        double sum = 0.0;
        for (size_t c = 0; c < peers_.size(); ++c) {
            if (c >= split_.per.size() || split_.per[c] <= 0 || !peers_[c]) continue;
            const double g = card_gbps(peers_[c]->device());
            if (g <= 0.0) return;
            sum += g;
        }
        peer_gbps = sum;
        return;
    }
    const core::PeerExperts* p = peer_for(layer);
    if (p == nullptr) return;
    peer_gbps = card_gbps(p->device());
}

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
    if (!s_.shared_ram_ok || any_per_expert() || !peers_.empty()) return false;
    // Registration rounds each per-layer span up to 2 MiB; canonical offsets advance by unpadded layer sizes,
    // so a layer size that is not a 2 MiB multiple would make neighbouring registrations overlap.
    for (int l = 0; l < n_layers_; ++l)
        if (((uint64_t) n_expert_ * s_.layers[(size_t) l].blob_bytes) % (2ull << 20) != 0) return false;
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
    uint64_t region = 0;
    for (int l = 0; l < n_layers_; ++l)
        region += (uint64_t) n_expert_ * s_.layers[(size_t) l].blob_bytes;
    if (region == 0) return false;
    uint64_t fp = 1469598103934665603ull;
    const auto mix = [&](uint64_t v) { fp = core::fnv1a64((const uint8_t*) &v, sizeof(v), fp); };
    mix(2);  // representation version: canonical pack bytes, sparse-down transformed by the owner before ready
    mix((uint64_t) n_layers_);
    mix((uint64_t) n_expert_);
    mix(region);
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
        at += (uint64_t) n_expert_ * s_.layers[(size_t) l].blob_bytes;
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
        bytes[(size_t) l] = (uint64_t) n_expert_ * s_.layers[(size_t) l].blob_bytes;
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

bool ExpertTier::load_ram(core::LoadPlan& plan, std::string& err) {
    uint64_t max_blob = 0;
    for (const ExpertTierSpec::Layer& e : s_.layers) max_blob = std::max<uint64_t>(max_blob, e.blob_bytes);
    if (shared_held_) {
        // Complete copies-only packing only: device homes, peer homes or file spill would write back into
        // RAM places, which the shared (immutable) region cannot take. Anything else closes the region and
        // falls through to the private tier with the placement already planned.
        if (homes_.main == 0 && homes_.peer == 0 && homes_.file == 0 && homes_.ram == n_expert_ && peers_.empty()) {
            cover_ = n_expert_;
            ram_.assign((size_t) n_layers_, nullptr);
            ram_idx_.assign((size_t) n_layers_ * (size_t) n_expert_, -1);
            ram_compact_.assign((size_t) n_layers_, 0);
            ram_compact_span_.assign((size_t) n_layers_, 0);
            ram_compact_off_.assign((size_t) n_layers_ * (size_t) n_expert_, 0);  // unused (compact off); sized like the private path
            last_miss_.assign((size_t) n_layers_ * (size_t) n_expert_, 0);        // lookup() derefs this unguarded
            spare_.assign((size_t) n_layers_, -1);  // canonical backing needs no swap spare: no home ever leaves for RAM
            for (int l = 0; l < n_layers_; ++l) {
                ram_[(size_t) l] = shared_ram_.data() + shared_layer_off_[(size_t) l];
                ram_compact_span_[(size_t) l] = (uint64_t) n_expert_ * s_.layers[(size_t) l].blob_bytes;
                for (int e = 0; e < n_expert_; ++e)
                    ram_idx_[(size_t) l * (size_t) n_expert_ + (size_t) e] = e;
            }
            ram_allocations_.resize((size_t) n_layers_);
            ram_queued_ = true;
            ram_t0_ = std::chrono::steady_clock::now();
            if (shared_owner_) {
                const int experts_file = plan.file_fd(s_.fd);
                for (int l = 0; l < n_layers_; ++l)
                    for (int e = 0; e < n_expert_; ++e) {
                        core::LoadItem it;
                        it.file = experts_file;
                        it.off = blob_off_at(l, e);
                        it.bytes = blob_bytes_at(l, e);
                        it.host = ram_ptr(l, e);
                        plan.add(it);
                    }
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
    }
    cover_ = homes_.ram;
    ram_.assign((size_t) n_layers_, nullptr);
    ram_idx_.assign((size_t) n_layers_ * n_expert_, -1);
    place_off_.assign((size_t) n_layers_, {});
    free_places_.assign((size_t) n_layers_, {});
    last_miss_.assign((size_t) n_layers_ * n_expert_, 0);
    ema_main_.clear();
    ema_peer_.clear();
    ema_obs_.clear();
    std::vector<int32_t> device_home;   // [layer * n_expert + e] the slot of a home on either card, or -1
    if (homes_.main > 0 || homes_.peer > 0) device_home.assign((size_t) n_layers_ * n_expert_, -1);
    if (!peers_.empty()) {   // peer_owner_ keeps the global slot l * homes_.peer + n; each card numbers its own from 0
        ema_main_.assign((size_t) n_layers_, 0.0f);
        ema_peer_.assign((size_t) n_layers_, 0.0f);
        ema_obs_.assign((size_t) n_layers_, 0u);
        peer_owner_.assign((size_t) n_layers_ * homes_.peer, -1);
        for (size_t c = 0; c < peers_.size(); ++c) {
            std::vector<int64_t> sizes;
            for (int l = split_.on() ? 0 : blocks_.lo[c]; l < (split_.on() ? n_layers_ : blocks_.hi[c]); ++l) {
                const int lead = homes_.main > 0 ? homes_.main : std::min((int) base_n(l), homes_.ram);
                for (int s = 0; s < homes_.peer; ++s) {
                    if (split_.on() && split_.card[(size_t) s] != c) continue;   // another card's slot
                    const int64_t sz = (peer_compact_ && has_per_expert(l))
                                           ? (int64_t) blob_bytes_at(l, ranked(l, lead + s))
                                           : (int64_t) s_.layers[(size_t) l].blob_bytes;
                    sizes.push_back(sz);
                }
            }
            if (!peers_[c]->open_slots(sizes, err)) return false;
            // scratch slots for the misses the card fetches over its own link, in what its homes leave above its reserve
            const uint64_t prefill_keep = c < peer_init_room_.size() ? peer_prefill_keep(peer_init_room_[c]) : 0;
            const uint64_t keep = ((uint64_t) std::max(s_.peer_reserve_for(c), 0) << 20) + prefill_keep, room = peers_[c]->room();
            const uint64_t slot = (max_blob + 255) / 256 * 256;
            const int n = room > keep ? (int) std::min<uint64_t>(core::policy::kPeerFetchSlots, (room - keep) / slot) : 0;
            std::string se;
            if (n > 0 && !peers_[c]->open_scratch(n, max_blob, se))
                basalt::log::warn(s_.area.c_str(), "second card GPU %d fetches no misses over its link: %s",
                                  peers_[c]->device(), se.c_str());
        }
    }
    // Copies-only beside a second card (ram_places_ > homes_.ram, set by open() only for a lead-copies tier): the hottest
    // experts the second card homes are held in RAM as well, as many a layer as the estimate counted (lead_dup_in_layer).
    int most = cover_;
    std::vector<double> peer_group_share(peers_.size(), 0.0);
    for (int l = 0; l < n_layers_; ++l) {
        std::vector<int> held;
        int n_main = 0, n_peer = 0;
        int dup_left = ram_places_ > homes_.ram ? core::policy::lead_dup_in_layer((int) base_n(l), homes_.ram, homes_.peer, ram_places_) : 0;
        double stripe_share = 0.0;
        const bool uniform = !peer_compact_ && !has_per_expert(l);
        if (uniform && !lead_on_ && homes_.peer > 0 && !peers_.empty()) {
            double main_gbps = 0.0, peer_gbps = 0.0;
            peer_bandwidths(l, main_gbps, peer_gbps);
            stripe_share = core::policy::peer_stripe_share(main_gbps, peer_gbps, uniform);
            if (stripe_share > 0.0) {
                if (split_.on() && split_.total() > 0) {
                    for (size_t c = 0; c < peers_.size() && c < split_.per.size(); ++c) {
                        if (split_.per[c] > 0) {
                            const double card_share = stripe_share * (double) split_.per[c] / (double) split_.total();
                            peer_group_share[c] = std::max(peer_group_share[c], card_share);
                        }
                    }
                } else {
                    for (size_t c = 0; c < peers_.size(); ++c) {
                        if (l >= blocks_.lo[c] && l < blocks_.hi[c]) {
                            peer_group_share[c] = std::max(peer_group_share[c], stripe_share);
                            break;
                        }
                    }
                }
            }
        }
        for (int r = 0; r < n_expert_; ++r) {
            const int e = ranked(l, r);
            const size_t idx = (size_t) l * n_expert_ + e;
            switch (core::policy::place_of_rank(homes_, homes_.main > 0 ? 0 : (int) base_n(l), r, stripe_share)) {
                case core::policy::Place::Main: {
                    int32_t slot = -1;
                    if (base_cap_.empty()) {
                        slot = (int32_t) (base_lo_[(size_t) l] + n_main++);
                    } else {
                        const uint64_t need = blob_bytes_at(l, e);
                        uint64_t best_cap = ~0ull;
                        const int64_t lo = base_lo_[(size_t) l], hi = lo + base_n(l);
                        for (int64_t s = lo; s < hi; ++s) {
                            if (owner_[(size_t) s] >= 0) continue;
                            const uint64_t cap = slot_cap(l, (int32_t) s);
                            if (cap >= need && cap < best_cap) {
                                best_cap = cap;
                                slot = (int32_t) s;
                            }
                        }
                        if (slot < 0) {
                            err = s_.name + ": no main-card slot fits expert " + std::to_string(e) + " in layer " +
                                  std::to_string(l);
                            return false;
                        }
                        ++n_main;
                    }
                    res_[idx] = slot;
                    owner_[(size_t) slot] = e;
                    device_home[idx] = slot;
                    break;
                }
                case core::policy::Place::Peer: {
                    const int32_t slot = (int32_t) ((int64_t) l * homes_.peer + n_peer);   // global
                    const int32_t local = peer_local_of(l, n_peer);
                    peers_[(size_t) peer_card_of(l, n_peer)]->admit(l, e, local);
                    ++n_peer;
                    peer_owner_[(size_t) slot] = e;
                    device_home[idx] = local;   // the load sink finds the card from the expert (home_card)
                    if (dup_left > 0) {   // the peer ranks come in routing order: the first ones past the RAM head
                        held.push_back(e);
                        --dup_left;
                    }
                    break;
                }
                case core::policy::Place::Ram: held.push_back(e); break;
                case core::policy::Place::File: break;
            }
        }
        std::sort(held.begin(), held.end());
        for (size_t i = 0; i < held.size(); ++i) ram_idx_[(size_t) l * n_expert_ + held[i]] = (int32_t) i;
        most = std::max(most, (int) held.size());
    }
    cover_ = most;
    for (size_t c = 0; c < peers_.size(); ++c) peers_[c]->set_group_share(peer_group_share[c]);
    if (cover_ <= 0 && device_home.empty()) return true;
    if (cover_ > 0) {
        for (int l = 0; l < n_layers_; ++l) {
            // A v8 layer with nothing in the file packs its RAM experts at their exact sizes, with a free place of each
            // size a home can leave in where there is RAM for them; without, the main card's homes stay pinned and only
            // the ext_ copies follow use. A RAM tier that also holds the lead copies is packed the same way, as its layers
            // differ in how many they hold. Any other layer has places that take any expert, one more where experts move.
            if ((has_per_expert(l) || lead_on_) && homes_.file == 0) {
                std::vector<uint64_t>& off = place_off_[(size_t) l];
                off.push_back(0);
                for (int e = 0; e < n_expert_; ++e)   // the places are numbered in the experts' order
                    if (pinned(l, e)) off.push_back(off.back() + blob_bytes_at(l, e));
                if (!home_swaps_) continue;
                for (const uint64_t bytes : swap_sizes(l)) {
                    free_places_[(size_t) l].push_back((int32_t) off.size() - 1);
                    off.push_back(off.back() + bytes);
                }
            } else if (ram_moves()) {
                free_places_[(size_t) l].push_back(cover_);
            }
        }
    }
    ram_t0_ = std::chrono::steady_clock::now();
    ram_queued_ = true;
    // the layout: one span per layer, its free places included
    ram_allocations_.resize((size_t) n_layers_);
    uint64_t ram_total = 0;
    for (int l = 0; l < n_layers_; ++l) {
        if (cover_ <= 0) continue;
        ram_total += core::ram_padded(ram_span(l));
    }
    const bool huge = !core::pin_reaches_cma(ram_total);   // (see pin_reaches_cma)
    // the mapping reaches the model's own cards only: an offloaded encoder/drafter card visible after them is no
    // reader of the RAM tier (mapping a host VMM arena into it pressures its residency for nothing).
    std::vector<int> host_devices;
    host_devices.reserve(s_.gpus.cards.size());
    for (const auto& c : s_.gpus.cards) host_devices.push_back(c.device);
    const bool scoped = !host_devices.empty();
    const bool all_devices = scoped ? host_devices.size() > 1 : !peers_.empty();
    const std::vector<int>* scope = scoped ? &host_devices : nullptr;
    const uint64_t card_slots = (uint64_t) cache_.mapped_bytes();
    for (int l = 0; l < n_layers_; ++l) {
        if (cover_ <= 0) continue;
        if (!ram_allocations_[(size_t) l].allocate(ram_span(l), true, huge, all_devices, scope, card_slots)) {
            err = s_.name + ": cannot allocate the RAM expert tier";
            return false;
        }
        ram_[(size_t) l] = ram_allocations_[(size_t) l].data();
    }
    // every expert's blob: into its RAM place, and onto the card that is its home, in the start's pass (the file's
    // share is not read)
    const int experts_file = plan.file_fd(s_.fd);
    int main_device = 0;
    const bool device_known = cudaGetDevice(&main_device) == cudaSuccess;
    // Bounded registrations need the whole tier's ordered budget. Otherwise register each
    // completed layer while the other workers are already reading the following layers.
    const bool pipeline = device_known && cover_ > 0 && !platform::kBoundHostRegistration && huge;
    if (pipeline) ram_pins_.resize(ram_allocations_.size());
    for (int l = 0; l < n_layers_; ++l) {
        core::LoadItem::Completion ready;
        if (pipeline) {
            ready = std::make_shared<std::function<void()>>([this, l, main_device] {
                auto& pin = ram_pins_[(size_t) l];
                if (pin.registered_bytes || !pin.refused.empty()) return;
                if (cudaSetDevice(main_device) == cudaSuccess)
                    pin = core::pin_ram(ram_allocations_[(size_t) l], {}, false);
                else
                    (void) cudaGetLastError();   // retry on the owning thread at land_ram
            });
        }
        for (int e = 0; e < n_expert_; ++e) {
            const size_t idx = (size_t) l * n_expert_ + (size_t) e;
            core::LoadItem it;
            it.file = experts_file;
            it.off = blob_off_at(l, e);
            it.bytes = blob_bytes_at(l, e);
            if (ram_idx_[idx] >= 0) {
                it.host = ram_ptr(l, e);
                it.ready = ready;
                plan.add(it);
                it.ready.reset();
                it.host = nullptr;
            }
            if (!device_home.empty() && device_home[idx] >= 0) {
                const int32_t home = device_home[idx];
                if (res_[idx] >= 0) {
                    it.dev = const_cast<uint8_t*>(slot_ptr(home));
                    it.device = main_device;
                } else {
                    core::PeerExperts* pc = peers_[(size_t) home_card(l, e)].get();
                    it.dev = pc->slot_ptr(home);
                    it.device = pc->device();
                }
                plan.add(it);
            }
        }
    }
    return true;
}

bool ExpertTier::init_mxfp4_sectors(int target_layers, std::string& err) {
    using namespace kernels::cpu::sectors;
    if (target_layers < 1 || target_layers >= n_layers_ || s_.n_embd != 768 || s_.n_ff != 4096 ||
        homes_.file || !homes_.main || !cover_ || homes_.peer || !peers_.empty() || split_stage() || s_.shared_pool ||
        s_.diag_tier_ram >= 0 || s_.diag_tier_vram >= 0 || !fmt_at_.empty() ||
        !pool_ || pool_->active_workers() < 2 || !kernels::cpu::cpu_avx512_ok())
        return true;
    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        err = "checking the resident MXFP4 device";
        return false;
    }
    if (prop.major != 12 || prop.minor != 0 || prop.sharedMemPerBlockOptin < kParity) return true;
    Placement plan;
    // Nothing is rearranged until every plane in every target layer is accounted for.
    for (int l = 0; l < target_layers; ++l) {
        const auto& f = fmt_[(size_t) l];
        if (f.down_sectors || f.sparse_down || f.bytes != 2 * kPlane || f.gu_type != GGML_TYPE_MXFP4 ||
            f.d_type != GGML_TYPE_MXFP4 || f.up_type != GGML_TYPE_MXFP4 || f.relu2_cap != 16.f ||
            f.up_off || f.up_row != 408 || f.down_off != kPlane || f.d_row != kStride || f.h_bytes != 4352 ||
            f.act_bytes != 816 || f.tail || s_.layers[(size_t) l].has_per_expert() ||
            s_.layers[(size_t) l].blob_bytes != f.bytes) return true;
        for (int e = 0; e < n_expert_; ++e) {
            const int32_t slot = res_[(size_t) l * n_expert_ + e];
            if ((slot >= 0) == pinned(l, e)) return true;   // require exactly one private home
            auto* p = slot >= 0 ? const_cast<uint8_t*>(slot_ptr(slot)) : ram_ptr(l, e);
            if (!p) return true;
            (slot >= 0 ? plan.device : plan.host).push_back(p + kPlane);
        }
    }
    auto distinct = [](std::vector<uint8_t*>& planes) {
        std::sort(planes.begin(), planes.end(), std::less<uint8_t*>{});
        uintptr_t end = 0;
        for (auto* p : planes) {
            const uintptr_t address = reinterpret_cast<uintptr_t>(p);
            if (address < end || address % 64 != 0) return false;
            end = address + 2 * kPlane;
        }
        return true;
    };
    if (!distinct(plan.host) || !distinct(plan.device)) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (!plan.apply(*pool_, false)) {
        err = "arranging resident MXFP4 experts";
        return false;
    }
    if (plan.rejected.load(std::memory_order_relaxed)) {
        if (!plan.apply(*pool_, true)) {
            err = "restoring resident MXFP4 experts";
            return false;
        }
        basalt::log::info(s_.area.c_str(), "restored ordinary MXFP4 layout for extended exponent range");
        return true;
    }
    for (int l = 0; l < target_layers; ++l) fmt_[(size_t) l].down_sectors = true;
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info(s_.area.c_str(), "MXFP4 sectors in %d target layers, %zu RAM, %zu GPU, %.3f s",
                      target_layers, plan.host.size(), plan.device.size(), dt);
    return true;
}

bool ExpertTier::attach(std::string& err) {
    if (!land_ram(err)) return false;
    // Readers have finished. Convert private homes before plan_ext() can copy a RAM expert to the card.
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
    if (homes_.main == 0 && !seed_copies(0, /*base_shares=*/true)) {
        err = s_.name + ": failed to seed the VRAM expert tier";
        return false;
    }
    promoted_ = 0;
    if (!plan_ext(err) || !open_route(err)) return false;   // after the RAM tier is pinned: its registration takes VRAM too
    open_fetch_scratch();
    for (size_t c = 0; c < shares_.size(); ++c) tune_share(c);
    return true;
}

// Permute every RAM and main-card VRAM home expert's MXFP4 down matrix column-major once before seeding card copies
// so CPU, GPU decode, GPU ext promotions, and prompt staging share one layout with no per-transfer unpermute.
// With permute=false (a shared-region attacher) only the sparse_down metadata is adopted: the owner's transform
// is already in the region.
bool ExpertTier::init_sparse_down(std::string& err, bool permute) {
    namespace kc = kernels::cpu;
    if (!s_.sparse_down || !(kc::cpu_avx512_novbmi_ok() || kc::cpu_avx2_ok()) || n_layers_ <= 0) return true;
    if (homes_.file > 0 || !peers_.empty() || any_per_expert() || homes_.main + cover_ != n_expert_) return true;
    if (!kc::mxfp4_sparse_down_fits(s_.n_embd, s_.n_ff)) return true;
    const size_t down_bytes = (size_t) s_.n_embd * (size_t) (s_.n_ff / 32) * 17u;
    for (int l = 0; l < n_layers_; ++l) {
        const kc::NativeFmt& f = fmt_[(size_t) l];
        if (f.down_sectors || f.relu2_cap <= 0.f || f.up_type != GGML_TYPE_MXFP4 || f.d_type != GGML_TYPE_MXFP4 || f.tail != 0 ||
            f.n_embd != s_.n_embd || f.n_ff != s_.n_ff || f.bytes != f.down_off + down_bytes ||
            s_.layers[(size_t) l].blob_bytes != f.bytes)
            return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (permute && homes_.main > 0) {
        std::vector<uint8_t*> dev_downs;
        dev_downs.reserve((size_t) n_layers_ * (size_t) homes_.main);
        for (int l = 0; l < n_layers_; ++l) {
            const size_t down_off = fmt_[(size_t) l].down_off;
            for (int64_t s = base_lo_[(size_t) l]; s < base_lo_[(size_t) l] + base_n(l); ++s) {
                if (owner_[(size_t) s] < 0) continue;
                dev_downs.push_back(const_cast<uint8_t*>(slot_ptr((int32_t) s)) + down_off);
            }
        }
        if (!dev_downs.empty()) {
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (!core::device_memory(-1, free_b, total_b, why) || free_b <= down_bytes) {
                basalt::log::warn(s_.area.c_str(),
                                  "sparse column-major W_down disabled: insufficient free VRAM (%llu bytes for %zu)",
                                  (unsigned long long) free_b, down_bytes);
                return true;
            }
            size_t max_slots = std::min<size_t>(64, dev_downs.size());
            max_slots = std::min(max_slots, std::max<size_t>(1, (size_t) ((free_b / 4) / down_bytes)));
            uint8_t* vram_scratch = nullptr;
            size_t scratch_bytes = 0;
            for (size_t slots = max_slots; slots >= 1; slots /= 2) {
                const size_t bytes = slots * down_bytes;
                if (cudaMalloc(&vram_scratch, bytes) == cudaSuccess) {
                    scratch_bytes = bytes;
                    break;
                }
                (void) cudaGetLastError();
            }
            if (!vram_scratch) {
                basalt::log::warn(s_.area.c_str(),
                                  "sparse column-major W_down disabled: no VRAM scratch for %zu bytes", down_bytes);
                return true;
            }
            cudaError_t ce = core::permute_mxfp4_down_colmajor_batch(dev_downs.data(), (int) dev_downs.size(), s_.n_embd,
                                                                     s_.n_ff, vram_scratch, scratch_bytes, nullptr);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(nullptr);
            cudaFree(vram_scratch);
            if (ce != cudaSuccess) {
                (void) cudaGetLastError();
                err = s_.name + ": sparse column-major W_down GPU permute failed (" + cudaGetErrorString(ce) + ")";
                return false;
            }
        }
    }
    if (permute && cover_ > 0) {
        const int n_threads = std::clamp((int) std::thread::hardware_concurrency() / 2, 1, 16);
        std::atomic<int> next{0};
        std::vector<std::thread> workers;
        for (int t = 0; t < n_threads; ++t)
            workers.emplace_back([&] {
                for (int l; (l = next.fetch_add(1, std::memory_order_relaxed)) < n_layers_;)
                    for (int e = 0; e < n_expert_; ++e)
                        if (ram_idx_[(size_t) l * n_expert_ + e] >= 0)
                            kc::mxfp4_permute_down_colmajor(ram_ptr(l, e) + fmt_[(size_t) l].down_off, s_.n_embd,
                                                            s_.n_ff);
            });
        for (std::thread& w : workers) w.join();
    }
    sparse_down_ = true;
    for (int l = 0; l < n_layers_; ++l) fmt_[(size_t) l].sparse_down = true;
    if (!permute) {
        basalt::log::info(s_.area.c_str(), "sparse column-major W_down: %d layers x %d experts already permuted in the shared region",
                          n_layers_, n_expert_);
    } else {
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (homes_.main > 0)
            basalt::log::info(s_.area.c_str(), "sparse column-major W_down: %d layers x (%d VRAM + %d RAM) experts permuted in %.2f s",
                              n_layers_, homes_.main, cover_, dt);
        else
            basalt::log::info(s_.area.c_str(), "sparse column-major W_down: %d layers x %d experts permuted in %.2f s",
                              n_layers_, n_expert_, dt);
    }
    return true;
}

// Non-evicting flat byte-packed PCIe fetch scratch from headroom left after base/ext VRAM slots. Before the first
// prompt loads prefill/cuBLAS modules keeps free_floor_ + 192 MiB untouched; after reclaim() keeps + 64 MiB.
// Double-buffered (2 banks + 2 events) when each bank holds at least 4 max-size blobs; else 1 bank or off.
void ExpertTier::open_fetch_scratch(bool after_reclaim) {
    if (s_.fetch_scratch <= 0 || fetch_scratch_max_blob_ == 0 || fetch_scratch_ != nullptr ||
        direct_vram_ssd_ || s_.diag_tier_frozen || cover_ <= 0 || (reads_.is_open() && !s_.fetch_spill_hits))
        return;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return;
    const uint64_t headroom = after_reclaim ? (64ull << 20) : (192ull << 20);
    const uint64_t keep = free_floor_ + headroom;
    if (free_b <= keep) return;
    const uint64_t avail = free_b - keep;
    const uint64_t max_blob = fetch_scratch_max_blob_;
    const uint64_t want_bank = ((uint64_t) s_.fetch_scratch * max_blob) & ~uint64_t(255u);
    if (want_bank < max_blob) return;
    const uint64_t min_bank = std::min<uint64_t>(want_bank, uint64_t{4} * max_blob);
    int banks = 0;
    uint64_t bank_bytes = 0;
    if (avail >= 2 * want_bank) {
        banks = 2;
        bank_bytes = want_bank;
    } else if (s_.admit_uses == 0 && avail >= 2 * min_bank) {
        banks = 2;
        bank_bytes = (avail / 2) & ~uint64_t(255u);
    } else if (avail >= want_bank) {
        banks = 1;
        bank_bytes = want_bank;
    } else if (avail >= min_bank) {
        banks = 1;
        bank_bytes = avail & ~uint64_t(255u);
    } else {
        return;
    }
    const size_t total_alloc = (size_t) banks * (size_t) bank_bytes;
    bool ev_ok = true;
    for (int i = 0; i < banks; ++i)
        if (cudaEventCreateWithFlags(&fetch_done_ev_[i], cudaEventDisableTiming) != cudaSuccess) ev_ok = false;
    if (ev_ok && cudaMalloc(&fetch_scratch_, total_alloc) == cudaSuccess) {
        fetch_scratch_banks_ = banks;
        fetch_scratch_bank_bytes_ = bank_bytes;
        fetch_scratch_bank_ = 0;
        fetch_scratch_used_ = false;
        fetch_scratch_released_[0] = fetch_scratch_released_[1] = false;
    } else {
        (void) cudaGetLastError();
        for (int i = 0; i < 2; ++i) {
            if (fetch_done_ev_[i]) {
                cudaEventDestroy(fetch_done_ev_[i]);
                fetch_done_ev_[i] = nullptr;
            }
        }
        fetch_scratch_ = nullptr;
        fetch_scratch_banks_ = 0;
        fetch_scratch_bank_bytes_ = 0;
    }
}

void ExpertTier::close_fetch_scratch() {
    if (fetch_stream_) cudaStreamSynchronize(fetch_stream_);
    for (int i = 0; i < 2; ++i) {
        if (fetch_done_ev_[i]) {
            if (fetch_scratch_released_[i]) cudaEventSynchronize(fetch_done_ev_[i]);
            cudaEventDestroy(fetch_done_ev_[i]);
            fetch_done_ev_[i] = nullptr;
        }
        fetch_scratch_released_[i] = false;
    }
    if (fetch_scratch_) {
        cudaFree(fetch_scratch_);
        fetch_scratch_ = nullptr;
    }
    fetch_scratch_banks_ = 0;
    fetch_scratch_bank_bytes_ = 0;
    fetch_scratch_bank_ = 0;
    fetch_scratch_used_ = false;
}

bool ExpertTier::held(int layer, int e) const {
    return res_[(size_t) layer * n_expert_ + e] >= 0 || peer_blob(layer, e) != nullptr;
}

// The lossy routing flags' table, counters and zero row, once the slots are placed; off when every expert is held.
bool ExpertTier::open_route(std::string& err) {
    if (s_.route_tail_skip <= 0 && s_.route_prior <= 0.0f) return true;
    bool all = true;
    for (int l = 0; all && l < n_layers_; ++l)
        for (int e = 0; all && e < n_expert_; ++e) all = held(l, e);
    if (all) {
        if (s_.route_tail_skip > 0) basalt::log::info(s_.area.c_str(), "route-tail-skip is off: every expert is held by a GPU");
        if (s_.route_prior > 0.0f) basalt::log::info(s_.area.c_str(), "route-prior is off: every expert is held by a GPU");
        return true;
    }
    const size_t n = (size_t) n_layers_ * n_expert_;
    if (cudaMalloc((void**) &held_dev_, n * 4) != cudaSuccess || cudaHostAlloc((void**) &held_pin_, n * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc((void**) &route_counts_, 8 * 8) != cudaSuccess || cudaMemset(route_counts_, 0, 8 * 8) != cudaSuccess ||
        cudaMalloc((void**) &zero_row_, (size_t) s_.n_embd * 4) != cudaSuccess || cudaMemset(zero_row_, 0, (size_t) s_.n_embd * 4) != cudaSuccess ||
        cudaMemset(held_dev_, 0xff, n * 4) != cudaSuccess || cudaEventCreateWithFlags(&held_ev_, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = s_.name + ": cannot allocate the lossy routing flags' tables";
        return false;
    }
    held_pub_.assign(n, -1);
    route_tail_skip_ = s_.route_tail_skip;
    route_prior_ = s_.route_prior;
    return true;
}

void ExpertTier::publish_held(cudaStream_t stream) {
    if (held_dev_ == nullptr) return;
    cudaEventSynchronize(held_ev_);   // the last publish's copies have read the staging
    const size_t ne = (size_t) n_expert_;
    for (int l = 0; l < n_layers_;) {
        // a run of layers that changed goes out in one copy
        const auto changed = [&](int layer) {
            bool c = false;
            int32_t* pin = held_pin_ + (size_t) layer * ne;
            int32_t* pub = held_pub_.data() + (size_t) layer * ne;
            for (int e = 0; e < n_expert_; ++e) {
                const int32_t v = held(layer, e) ? 0 : -1;
                c |= v != pub[e];
                pin[e] = pub[e] = v;
            }
            return c;
        };
        if (!changed(l)) {
            ++l;
            continue;
        }
        int hi = l + 1;
        while (hi < n_layers_ && changed(hi)) ++hi;
        cudaMemcpyAsync(held_dev_ + (size_t) l * ne, held_pin_ + (size_t) l * ne, (size_t) (hi - l) * ne * 4, cudaMemcpyHostToDevice, stream);
        l = hi + 1;   // layer hi was checked (and is unchanged, or past the end)
    }
    cudaEventRecord(held_ev_, stream);
}

kernels::ResidentTabs ExpertTier::held_tabs(int layer) const {
    kernels::ResidentTabs t;
    if (held_dev_ != nullptr) t.add(held_dev_ + (size_t) layer * n_expert_);
    return t;
}

// The RAM tier's experts have landed (the pass's pinned staging is freed by then): its spans are pinned.
bool ExpertTier::land_ram(std::string& err) {
    if (!ram_queued_) return true;
    if (shared_held_) {
        // The owner has landed its reads (attach() transforms and publishes next); an attacher waits for
        // that publication here, before anything reads the region. Pinning is separate (shared_pin in
        // attach, after the transform), so the private pinning below does not run.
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
    if (cover_ > 0) {
        uint64_t host_pinned = 0;
        for (const auto& a : ram_allocations_)
            if (a.allocation_pinned()) host_pinned += a.capacity();
        if (ram_pins_.empty()) {
            ram_pins_ = core::pin_ram_spans(ram_allocations_, /*mapped=*/false);
        } else {
            for (size_t i = 0; i < ram_pins_.size(); ++i)
                if (!ram_pins_[i].registered_bytes && ram_pins_[i].refused.empty())
                    ram_pins_[i] = core::pin_ram(ram_allocations_[i], {}, false);
        }
        if (host_pinned)
            basalt::log::info(s_.area.c_str(), "RAM expert tier: %.2f GiB CUDA-pinned through host VMM", host_pinned / 1073741824.0);
        int unpinned = 0;
        for (const core::RamPin& p : ram_pins_) unpinned += p.registered_bytes == 0;
        if (unpinned > 0)
            basalt::log::warn(s_.area.c_str(), "RAM expert tier: %d of %d layers not pinned, locked: %s", unpinned, n_layers_,
                              ram_pins_[(size_t) n_layers_ - 1].lock_note.c_str());
        // Pinned past what the driver backs, the runtime stops answering on every card, and returning the pages does not
        // bring it back: the start ends here rather than at the first request.
        std::vector<int> cards{-1};   // the main card is the current one
        for (const auto& p : peers_) cards.push_back(p->device());
        std::string dead;
        if (!core::devices_allocate(cards, dead)) {
            err = s_.name + ": the device cannot allocate after pinning the RAM tier (" + dead +
                  "); pin less with a smaller --resident-budget-gib";
            return false;
        }
    }
    // Drop the experts' file pages on small ranges or when memory is tight; keep them cached when plenty of RAM remains free.
    if (!should_keep_page_cache(s_.range.size()))
        platform::advise_dontneed(s_.fd, s_.range.offset, s_.range.size());
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ram_t0_).count();
    uint64_t loaded_bytes = 0;
    for (int l = 0; l < n_layers_; ++l) loaded_bytes += held_bytes(l);
    basalt::log::info(s_.area.c_str(), "RAM expert tier %.1f GiB (%d of %d experts per layer) loaded in %.1f s",
                 (double) loaded_bytes / 1073741824.0, cover_, n_expert_, s);
    return true;
}

int ExpertTier::ranked(int layer, int r) const {
    return rank_.empty() ? r : rank_[(size_t) layer * n_expert_ + r];
}

void ExpertTier::append_profile(std::vector<std::pair<int32_t, int32_t>>& pairs) const {
    if (profile_looks_.empty()) return;
    std::vector<int32_t> order((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        for (int r = 0; r < n_expert_; ++r) order[(size_t) r] = ranked(l, r);
        rank_by_lookups(order, profile_looks_.data() + (size_t) l * n_expert_, [this, l](int e) { return blob_bytes_at(l, e); });
        for (int e : order) pairs.emplace_back(s_.profile_layer_lo + l, e);
    }
}

// Read the full profile, keeping experts in file order within each layer owned by this tier.
bool ExpertTier::load_rank(std::string& err) {
    const std::string& path = s_.expert_profile;
    if (path.empty()) return true;
    const int total_layers = s_.profile_layers > 0 ? s_.profile_layers : n_layers_;
    uint64_t bytes = 0;
    if (!platform::file_size(path, bytes)) {
        err = "cannot read the expert profile " + path;
        return false;
    }
    std::vector<std::pair<int32_t, int32_t>> pairs;
    int64_t slots = 0;
    if (!core::read_expert_profile(core::FileRange{path, 0, bytes}, total_layers, n_expert_, pairs, slots, err)) return false;
    return core::build_expert_rank(pairs, total_layers, s_.profile_layer_lo, n_layers_, n_expert_, rank_, err);
}

uint64_t ExpertTier::slot_cap(int layer, int32_t slot) const {
    const int64_t nb = base_slots();
    if (slot >= 0 && slot < nb) {
        if ((size_t) slot < base_cap_.size()) return base_cap_[(size_t) slot];
        return s_.layers[(size_t) layer].blob_bytes;
    }
    if (slot >= nb && (size_t) (slot - nb) < ext_cap_.size()) return ext_cap_[(size_t) (slot - nb)];
    return s_.layers[(size_t) layer].blob_bytes;
}

std::vector<int64_t> ExpertTier::base_counts_for(int64_t per_layer, bool allow_weighted) const {
    const bool weighted = allow_weighted && !s_.layer_weights.empty() && (int) s_.layer_weights.size() == n_layers_;
    const int64_t cap = base_layer_cap_ > 0 ? std::clamp<int64_t>(base_layer_cap_, per_layer, n_expert_) : n_expert_;
    return weighted ? core::policy::layer_slots(per_layer, s_.layer_weights, std::min<int64_t>(per_layer, s_.top_k), cap)
                    : std::vector<int64_t>((size_t) n_layers_, per_layer);
}

void ExpertTier::plan_layer_classes(int layer, int64_t N, std::vector<SlotClass>& out) const {
    out.clear();
    if (N <= 0) return;
    const uint64_t max_b = (s_.layers[(size_t) layer].blob_bytes + 255) / 256 * 256;
    if (!has_per_expert(layer)) {
        out.push_back({max_b, N});
        return;
    }
    std::vector<uint64_t> szs;
    for (int e = 0; e < n_expert_; ++e) {
        const uint64_t b = (blob_bytes_at(layer, e) + 255) / 256 * 256;
        if (b > 0 && std::find(szs.begin(), szs.end(), b) == szs.end()) szs.push_back(b);
    }
    std::sort(szs.begin(), szs.end());
    if (szs.size() <= 1) {
        out.push_back({szs.empty() ? max_b : szs[0], N});
        return;
    }
    const size_t M = szs.size();
    const int64_t K = std::min<int64_t>(n_expert_, N);
    const int64_t K2 = std::min<int64_t>(n_expert_, std::max<int64_t>(N, 100));
    std::vector<int64_t> cnt(M, 0);
    int64_t cum_used = 0;
    // Walk largest-to-smallest capacity classes using cumulative upper tails (> szs[i - 1]) so Hall's condition holds
    // for the top-N profile prefix and top-100 density (+1 slack, floor 2 on the largest class when N < n_expert_).
    for (size_t i = M - 1; i >= 1; --i) {
        const uint64_t prev_cap = szs[i - 1];
        int64_t c_raw = 0, c_dom_cnt = 0;
        for (int64_t r = 0; r < K2; ++r) {
            const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) r)) + 255) / 256 * 256;
            if (b > prev_cap) {
                ++c_dom_cnt;
                if (r < K) ++c_raw;
            }
        }
        const int64_t c_dom = (c_dom_cnt * N + K2 - 1) / K2;
        int64_t need_cum = std::max(c_raw, c_dom);
        if (i == M - 1 && N < n_expert_) need_cum = std::max<int64_t>(2, need_cum + 1);
        need_cum = std::min<int64_t>(N, need_cum);
        const int64_t take = std::max<int64_t>(0, need_cum - cum_used);
        cnt[i] = take;
        cum_used += take;
    }
    cnt[0] = std::max<int64_t>(0, N - cum_used);
    for (size_t i = 0; i < M; ++i)
        if (cnt[i] > 0) out.push_back({szs[i], cnt[i]});
}

bool ExpertTier::any_per_expert() const {
    for (int l = 0; l < n_layers_; ++l)
        if (has_per_expert(l)) return true;
    return false;
}

int64_t ExpertTier::fit_tiered_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap,
                                     bool allow_weighted) const {
    if (cap <= 0 || free_b <= room_reserve + floor_b) return 0;
    const uint64_t kVmmHeadroom = 4ull << 20;
    const uint64_t room = free_b - (room_reserve + floor_b);
    const uint64_t avail_b = room > kVmmHeadroom ? room - kVmmHeadroom : 0;
    if (cap >= n_expert_ && tiered_base_bytes(n_expert_, allow_weighted) <= avail_b) return n_expert_;
    int64_t lo = 0, hi = std::min<int64_t>(cap, n_expert_ - 1);
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (tiered_base_bytes(mid, allow_weighted) <= avail_b) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// The ext_ arena's classes mirror plan_layer_classes, but over the experts beyond the start's homes_.main: ext_ is the
// dynamic LRU cache for [rank_off, n_expert_), so its Hall condition counts only those ranks.
void ExpertTier::plan_ext_classes(int layer, int64_t N, std::vector<SlotClass>& out) const {
    out.clear();
    if (N <= 0) return;
    const uint64_t max_b = (s_.layers[(size_t) layer].blob_bytes + 255) / 256 * 256;
    if (!has_per_expert(layer)) {
        out.push_back({max_b, N});
        return;
    }
    const int64_t rank_off = homes_.file == 0 ? (homes_.main > 0 ? homes_.main : base_n(layer)) : 0;
    const int64_t avail = std::max<int64_t>(0, n_expert_ - rank_off);
    std::vector<uint64_t> szs;
    for (int64_t r = rank_off; r < n_expert_; ++r) {
        const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) r)) + 255) / 256 * 256;
        if (b > 0 && std::find(szs.begin(), szs.end(), b) == szs.end()) szs.push_back(b);
    }
    std::sort(szs.begin(), szs.end());
    if (szs.size() <= 1) {
        out.push_back({szs.empty() ? max_b : szs[0], N});
        return;
    }
    const size_t M = szs.size();
    const int64_t K = std::min<int64_t>(avail, N);
    const int64_t K2 = std::min<int64_t>(avail, std::max<int64_t>(N, 100));
    std::vector<int64_t> cnt(M, 0);
    int64_t cum_used = 0;
    for (size_t i = M - 1; i >= 1; --i) {
        const uint64_t prev_cap = szs[i - 1];
        int64_t c_raw = 0, c_dom_cnt = 0;
        for (int64_t r = 0; r < K2; ++r) {
            const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) (rank_off + r))) + 255) / 256 * 256;
            if (b > prev_cap) {
                ++c_dom_cnt;
                if (r < K) ++c_raw;
            }
        }
        const int64_t c_dom = (c_dom_cnt * N + K2 - 1) / K2;
        int64_t need_cum = std::max(c_raw, c_dom);
        if (i == M - 1 && N < avail) need_cum = std::max<int64_t>(2, need_cum + 1);
        need_cum = std::min<int64_t>(N, need_cum);
        const int64_t take = std::max<int64_t>(0, need_cum - cum_used);
        cnt[i] = take;
        cum_used += take;
    }
    cnt[0] = std::max<int64_t>(0, N - cum_used);
    for (size_t i = 0; i < M; ++i)
        if (cnt[i] > 0) out.push_back({szs[i], cnt[i]});
}

uint64_t ExpertTier::tiered_ext_bytes(int64_t ext_per_layer) const {
    std::vector<SlotClass> cls;
    uint64_t total = core::ExpertCache::kReadPast;
    for (int l = 0; l < n_layers_; ++l) {
        plan_ext_classes(l, ext_per_layer, cls);
        for (const SlotClass& sc : cls) total += (uint64_t) sc.count * sc.cap;
    }
    return total;
}

int64_t ExpertTier::fit_tiered_ext_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap) const {
    if (cap <= 0 || free_b <= room_reserve + floor_b) return 0;
    const uint64_t avail_b = free_b - (room_reserve + floor_b);
    int64_t lo = 0, hi = std::min<int64_t>(cap, n_expert_ - per_layer_);
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (tiered_ext_bytes(mid) <= avail_b) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

uint64_t ExpertTier::tiered_base_bytes(int64_t per_layer, bool allow_weighted) const {
    const std::vector<int64_t> counts = base_counts_for(per_layer, allow_weighted);
    std::vector<SlotClass> cls;
    uint64_t total = 0;
    for (int l = 0; l < n_layers_; ++l) {
        plan_layer_classes(l, counts[(size_t) l], cls);
        for (const SlotClass& sc : cls) total += (uint64_t) sc.count * sc.cap;
    }
    return total;
}

// The base arena's layout: per_layer slots in every layer, or, for copies with layer weights, the same total spread by them.
void ExpertTier::set_base(int64_t per_layer) {
    const std::vector<int64_t> n = base_counts_for(per_layer, homes_.main == 0);
    base_lo_.assign((size_t) n_layers_ + 1, 0);
    for (int l = 0; l < n_layers_; ++l) base_lo_[(size_t) l + 1] = base_lo_[(size_t) l] + n[(size_t) l];
}

// Copies the most routed RAM tier experts the main card does not hold yet into `n` slots of each layer.
void ExpertTier::seed_copies_enqueue(int64_t n_each, bool base_shares) {
    if (!base_ready()) return;
    const bool sized = !base_cap_.empty() || !ext_cap_.empty();
    // Placement stamps each copy. Keep profile order so a later prompt loan
    // chooses survivors by recency independently of the expert sizes.
    // A lead-copies tier stamps the hottest newest so a lend before any decode keeps them.
    int64_t want_all = 0, got_all = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t n = base_shares ? base_n(l) : n_each;
        const uint64_t top = lead_on_ ? tick_ + (uint64_t) std::max<int64_t>(n, 0) : 0;
        if (lead_on_) tick_ = top;
        int64_t placed = 0;
        for (int64_t r = 0; r < n_expert_ && placed < n; ++r) {
            const int e = ranked(l, (int) r);
            if (!pinned(l, e) || res_[(size_t) l * n_expert_ + e] >= 0) continue;
            const uint64_t stamp = lead_on_ ? core::policy::seed_stamp(top, placed) : 0;
            if (!place_with_reloc(l, e, homes_.main == 0, stamp)) {
                if (sized) continue;
                break;
            }
            ++placed;
        }
        want_all += n, got_all += placed;
    }
    basalt::log::info(s_.area.c_str(), "VRAM expert tier seed: %lld of %lld copy slots filled from the %d experts a layer held in RAM",
                      (long long) got_all, (long long) want_all, cover_);
}

bool ExpertTier::seed_copies(int64_t n_each, bool base_shares) {
    seed_copies_enqueue(n_each, base_shares);
    return finish_bulk();
}


int32_t ExpertTier::oldest_peer_slot(int layer, uint64_t& best_stamp, uint16_t& best_looks) const {
    const size_t base = (size_t) layer * n_expert_;
    int32_t slot = -1;
    best_stamp = ~0ull;
    best_looks = std::numeric_limits<uint16_t>::max();
    for (int64_t s = (int64_t) layer * homes_.peer; s < (int64_t) (layer + 1) * homes_.peer; ++s) {
        const int32_t po = peer_owner_[(size_t) s];
        const uint64_t st = stamp_[base + po];
        if (st == tick_) continue;
        if (!looks_.empty()) {
            const uint16_t lv = looks_[base + po];
            if (slot < 0 || core::policy::yields_before(lv, st, best_looks, best_stamp)) {
                best_looks = lv;
                best_stamp = st;
                slot = (int32_t) s;
            }
        } else if (st < best_stamp) {
            best_stamp = st;
            slot = (int32_t) s;
        }
    }
    return slot;
}

bool ExpertTier::move_to_peer(int layer, int e, const uint8_t* src) {
    if (homes_.peer == 0 || free_places_[(size_t) layer].empty()) return false;
    uint64_t oldest = ~0ull;
    uint16_t best_looks = 0;
    const int32_t slot = oldest_peer_slot(layer, oldest, best_looks);
    if (slot < 0) return false;
    uint64_t on_main = ~0ull;
    const uint64_t need = blob_bytes_at(layer, e);
    const int32_t main_slot = oldest_slot(layer, /*homes_too=*/true, on_main, need);
    const bool has_main = main_slot >= 0 && on_main != tick_;
    if (has_main && owner_[(size_t) main_slot] < 0) return false;   // fill a free main slot before evicting a peer home
    double main_gbps = 0.0, peer_gbps = 0.0;
    const bool uniform = !has_per_expert(layer);
    if (uniform) peer_bandwidths(layer, main_gbps, peer_gbps);
    const float em = ema_main_.empty() ? 0.0f : ema_main_[(size_t) layer];
    const float ep = ema_peer_.empty() ? 0.0f : ema_peer_[(size_t) layer];
    if (!core::policy::prefer_peer_promotion(oldest, on_main, has_main, main_gbps, peer_gbps, em, ep, uniform))
        return false;
    const size_t base = (size_t) layer * n_expert_;
    if (s_.admit_margin > 0 && !looks_.empty() && (int) looks_[base + e] < (int) best_looks + s_.admit_margin)
        return false;
    const int32_t out_e = peer_owner_[(size_t) slot];
    const uint64_t in_bytes = blob_bytes_at(layer, e);
    const uint64_t out_bytes = out_e >= 0 ? blob_bytes_at(layer, out_e) : s_.layers[(size_t) layer].blob_bytes;
    const int32_t place = take_place(layer, out_bytes);
    if (place < 0) return false;   // nowhere for the peer's home to go: it stays
    // `slot` is global (peer_owner_'s); the card is told its own number for it
    const int rank = (int) (slot - (int64_t) layer * homes_.peer);
    const int32_t local = peer_local_of(layer, rank);
    peer_moves_.push_back({layer, e, out_e, local, place, place_ptr(layer, place), src, in_bytes, out_bytes});
    peer_moves_.back().card = peer_card_of(layer, rank);
    peer_owner_[(size_t) slot] = e;
    ++promoted_;
    return true;
}

void ExpertTier::rebalance_peer(int layer, const int32_t* ids, int k) {
    if (s_.diag_tier_frozen || peers_.empty() || homes_.peer == 0 || homes_.main != 0 || homes_.file != 0) return;
    if (lead_on_ || has_per_expert(layer) || !cuda_pinned(layer) || free_places_[(size_t) layer].empty()) return;
    const uint32_t obs = ema_obs_[(size_t) layer];
    if (obs < 8u || (obs & 3u) != 0u) return;
    double main_gbps = 0.0, peer_gbps = 0.0;
    peer_bandwidths(layer, main_gbps, peer_gbps);
    const int dir = core::policy::peer_rebalance_dir(main_gbps, peer_gbps, ema_main_[(size_t) layer], ema_peer_[(size_t) layer]);
    if (dir <= 0) return;
    const size_t base = (size_t) layer * n_expert_;
    const uint64_t slot_stride = s_.layers[(size_t) layer].blob_bytes;
    // Main card overloaded: move one hot active main copy onto the peer, evicting the peer's coldest idle home.
    int hot_m = -1;
    uint16_t hot_looks = 0;
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        if (e < 0 || e >= n_expert_) continue;
        const int32_t ms = res_[base + e];
        if (ms < 0 || busy_[(size_t) ms] || !pinned(layer, e)) continue;
        const uint16_t lv = looks_.empty() ? 1 : looks_[base + e];
        if (hot_m < 0 || lv > hot_looks) { hot_m = e; hot_looks = lv; }
    }
    uint64_t oldest = ~0ull;
    uint16_t best_looks = 0;
    const int32_t slot = hot_m >= 0 ? oldest_peer_slot(layer, oldest, best_looks) : -1;
    if (slot < 0 || (!looks_.empty() && best_looks > hot_looks)) return;
    const int32_t out_e = peer_owner_[(size_t) slot];
    const int32_t place = take_place(layer, slot_stride);
    const int rank = (int) (slot - (int64_t) layer * homes_.peer);
    const int32_t local = peer_local_of(layer, rank);
    peer_moves_.push_back({layer, hot_m, out_e, local, place, place_ptr(layer, place), ram_ptr(layer, hot_m),
                           slot_stride, slot_stride});
    peer_moves_.back().card = peer_card_of(layer, rank);
    peer_owner_[(size_t) slot] = hot_m;
    ema_main_[(size_t) layer] = std::max(0.0f, ema_main_[(size_t) layer] - 1.0f);
    ema_peer_[(size_t) layer] += 1.0f;
    ++promoted_;
}
}  // namespace basalt::core
