// src/core/expert_tier_ram.cpp - the routed-expert tiers' RAM copies and route tables, the slot classes of a layer and
// the seeding of the base slots.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/ram_classes.hpp"
#include "basalt/core/profile_learning.hpp"
#include "basalt/platform/clock.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/core/region_copy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "../kernels/cpu/sectors/async.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {

bool ExpertTier::load_ram(core::LoadPlan& plan, std::string& err) {
    uint64_t max_blob = 0;
    for (const ExpertTierSpec::Layer& e : s_.layers) max_blob = std::max<uint64_t>(max_blob, e.blob_bytes);
    if (shared_held_ && load_shared_ram(plan)) return true;
    cover_ = homes_.ram;
    ram_.assign((size_t) n_layers_, nullptr);
    ram_idx_.assign((size_t) n_layers_ * n_expert_, -1);
    unique_leased_.assign((size_t) n_layers_ * n_expert_, 0);
    place_off_.assign((size_t) n_layers_, {});
    free_places_.assign((size_t) n_layers_, {});
    unique_swap_places_.assign((size_t) n_layers_, {});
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
        peer_slot_bytes_.assign((size_t) n_layers_ * homes_.peer, 0);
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
                    peer_slot_bytes_[(size_t) slot] =
                        (peer_compact_ && has_per_expert(l)) ? blob_bytes_at(l, e) : s_.layers[(size_t) l].blob_bytes;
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
        int n_tiered = 0, first_tiered = -1;
        int64_t tiered_experts = 0, uniform_experts = 0;
        uint64_t tiered_bytes = 0;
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
            } else if (homes_.file > 0 && (size_t) l < ram_class_caps_.size() && !ram_class_caps_[(size_t) l].empty()) {
                // With experts in the file the places are a cache's, reused by whatever is read next: a few size classes.
                std::vector<int> held_experts;   // [place] its expert, in the experts' order
                std::vector<uint64_t> all_bytes, off_gpu_bytes, held_sizes;
                for (int e = 0; e < n_expert_; ++e) {
                    all_bytes.push_back(blob_bytes_at(l, e));
                    if (!pinned(l, e)) continue;
                    held_experts.push_back(e);
                    held_sizes.push_back(all_bytes.back());
                }
                for (int r = 0; r < n_expert_; ++r) {
                    const auto at = core::policy::place_of_rank(homes_, homes_.main > 0 ? 0 : (int) base_n(l), r);
                    if (at == core::policy::Place::Ram || at == core::policy::Place::File)
                        off_gpu_bytes.push_back(blob_bytes_at(l, ranked(l, r)));
                }
                const auto plan_l = core::policy::plan_ram_class_slots(ram_class_caps_[(size_t) l], all_bytes, off_gpu_bytes,
                                                                       held_sizes, ram_moves());
                std::vector<uint64_t>& off = place_off_[(size_t) l];
                off.push_back(0);
                for (const uint64_t cap : plan_l.slot_caps) off.push_back(off.back() + cap);
                if (unique_swap_ > 0) {
                    // Each place takes the capacity of the slot it may lend (the deepest slots of this layer). A home
                    // swap can replace a slot's expert with one of the slot's full size, so the slot's capacity is the
                    // bound, not the blob it held at the load.
                    const int64_t bn = base_n(l);
                    const int64_t take = std::min<int64_t>(unique_swap_, bn);
                    for (int64_t i = 0; i < take; ++i) {
                        const int64_t k = bn - 1 - i;
                        const int32_t slot = (int32_t) (base_lo_[(size_t) l] + (size_t) k);
                        const uint64_t cap = slot_cap(l, slot);
                        unique_swap_places_[(size_t) l].push_back((int32_t) (off.size() - 1));
                        off.push_back(off.back() + cap);
                    }
                }
                for (size_t i = 0; i < held_experts.size(); ++i)
                    if (held_sizes[i] > place_cap(l, (int) i)) {
                        err = s_.name + ": no RAM place fits expert " + std::to_string(held_experts[i]) + " in layer " +
                              std::to_string(l);
                        return false;
                    }
                if (ram_moves()) free_places_[(size_t) l].push_back((int32_t) held_experts.size());
                if (n_tiered++ == 0) first_tiered = l;
                tiered_experts += (int64_t) held_experts.size();
                tiered_bytes += plan_l.total_bytes;
                const int64_t same_room = (int64_t) (plan_l.total_bytes / s_.layers[(size_t) l].blob_bytes);
                uniform_experts += std::max<int64_t>(0, same_room - (ram_moves() ? 1 : 0));
            } else if (ram_moves()) {
                free_places_[(size_t) l].push_back(cover_);
                for (int i = 0; i < unique_swap_; ++i) unique_swap_places_[(size_t) l].push_back(cover_ + 1 + i);
            }
        }
        if (n_tiered > 0) {
            std::string caps;
            for (const uint64_t cap : ram_class_caps_[(size_t) first_tiered]) {
                char b[32];
                std::snprintf(b, sizeof b, "%s%.2f", caps.empty() ? "" : " ", (double) cap / 1048576.0);
                caps += b;
            }
            basalt::log::info(s_.area.c_str(), "RAM expert tier size classes: %d of %d layers in %d classes [%s] MiB (%lld experts in %.2f GiB vs %lld uniform)",
                              n_tiered, n_layers_, (int) ram_class_caps_[(size_t) first_tiered].size(), caps.c_str(),
                              (long long) tiered_experts, (double) tiered_bytes / 1073741824.0, (long long) uniform_experts);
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
    const uint64_t card_slots = (uint64_t) cache_.mapped_bytes();
    // One range of addresses for all layers.  On Windows a reservation takes longer the more pinned memory lies below the
    // place it finds: 5 s in all when each layer of a 46 GiB tier reserved its own.  The range goes above a stretch that is
    // free again right after, where later reservations (the KV arrays) find theirs without passing the tier.
    // A layer's mapping rounds up to a host granule. Use separate reservations if that can exceed its padded span.
    if (platform::kPreferHostVmm && ram_total > 0) {
        const uint64_t granule = core::vmm::host_granularity();
        if (granule && core::ram_padded(1) % granule == 0) {
            constexpr uint64_t kBelow = 64ull << 30;
            uint8_t* below = core::vmm::reserve(kBelow);
            ram_range_ = core::vmm::reserve(ram_total);
            ram_range_bytes_ = ram_total;
            (void) core::vmm::release_range(below, kBelow);
        }
    }
    int main_device = 0;
    const bool device_known = cudaGetDevice(&main_device) == cudaSuccess;
    // Host VMM is pinned as it is backed, which takes a big tier about as long as its reads.  On one card a thread backs the
    // layers in order while the start reads, and each layer's reads wait for it (HostSpan).
    struct Layer { uint64_t bytes; uint8_t* at; std::shared_ptr<core::HostSpan> span; };
    std::vector<Layer> layers;
    const bool beside = device_known && ram_range_ != nullptr && !all_devices && !split_stage() && !s_.shared_pool;
    const auto back = [this, huge, all_devices, scoped, host_devices, card_slots](int l, const Layer& y) {
        const bool pin_layer = s_.diag_tier_pin_layers < 0 || l < s_.diag_tier_pin_layers;
        return ram_allocations_[(size_t) l].allocate(y.bytes, pin_layer, huge, all_devices, scoped ? &host_devices : nullptr, card_slots, y.at);
    };
    uint8_t* at = ram_range_;
    for (int l = 0; l < n_layers_; ++l) {
        if (cover_ <= 0) continue;
        const uint64_t span = ram_span(l);
        layers.push_back({span, at, beside ? std::make_shared<core::HostSpan>(at) : nullptr});
        if (!beside && !back(l, layers.back())) {
            err = s_.name + ": cannot allocate the RAM expert tier";
            return false;
        }
        ram_[(size_t) l] = beside ? at : ram_allocations_[(size_t) l].data();
        if (at != nullptr) at += core::ram_padded(span);
    }
    ++backing_epoch_;
    // every expert's blob: into its RAM place, and onto the card that is its home, in the start's pass (the file's
    // share is not read)
    const int experts_file = plan.file_fd(s_.fd);
    if (beside)
        ram_backing_ = std::thread([this, layers, back, main_device] {
            const bool current = cudaSetDevice(main_device) == cudaSuccess;
            for (size_t l = 0; l < layers.size(); ++l)
                layers[l].span->backed(current && !ram_backing_stop_ && back((int) l, layers[l]) ? ram_allocations_[l].data() : nullptr);
        });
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
                it.span = layers[(size_t) l].span;
                it.ready = ready;
                plan.add(it);
                it.ready.reset();
                it.host = nullptr;
                it.span = nullptr;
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

uint64_t ExpertTier::committed_ram() const {
    uint64_t n = 0;
    if (ram_backing_.joinable()) return n;   // backed beside the reads: the start's only RAM tier
    for (const core::RamAllocation& a : ram_allocations_)
        if (a.allocation_pinned()) n += a.capacity();
    return n;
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
    if (!shared_attach_transforms(err)) return false;
    if (homes_.main == 0 && !seed_copies(0, /*base_shares=*/true)) {
        err = s_.name + ": failed to seed the VRAM expert tier";
        return false;
    }
    promoted_ = 0;
    promoted_home_ = 0;
    promoted_peer_ = 0;
    upgraded_peer_ = 0;
    if (!plan_ext(err) || !open_route(err)) return false;   // after the RAM tier is pinned: its registration takes VRAM too
    open_fetch_scratch();
    open_promo_stage();
    for (size_t c = 0; c < shares_.size(); ++c) tune_share(c);
    return true;
}

// Permute every RAM and main-card VRAM home expert's MXFP4 down matrix column-major once before seeding card copies
// so CPU, GPU decode, GPU ext promotions, and prompt staging share one layout with no per-transfer unpermute.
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
    if (!permute)
        basalt::log::info(s_.area.c_str(), "sparse column-major W_down: %d layers x %d experts already permuted in the shared region",
                          n_layers_, n_expert_);
    else if (homes_.main > 0)
        basalt::log::info(s_.area.c_str(), "sparse column-major W_down: %d layers x (%d VRAM + %d RAM) experts permuted in %.2f s",
                          n_layers_, homes_.main, cover_, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    else
        basalt::log::info(s_.area.c_str(), "sparse column-major W_down: %d layers x %d experts permuted in %.2f s",
                          n_layers_, n_expert_, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

// Non-evicting flat byte-packed PCIe fetch scratch from headroom left after base/ext VRAM slots. Before the first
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
    if (shared_held_) return shared_await_landed(err);
    if (ram_backing_.joinable()) {
        ram_backing_.join();
        for (int l = 0; l < n_layers_; ++l) ram_[(size_t) l] = ram_allocations_[(size_t) l].data();   // where each landed
    }
    if (cover_ > 0) {
        uint64_t host_pinned = 0;
        for (const auto& a : ram_allocations_)
            if (a.allocation_pinned()) host_pinned += a.capacity();
        if (s_.diag_tier_pin_layers >= 0 && s_.diag_tier_pin_layers < n_layers_) {
            ram_pins_.assign((size_t) n_layers_, {});
            for (int l = 0; l < s_.diag_tier_pin_layers; ++l)
                ram_pins_[(size_t) l] = core::pin_ram(ram_allocations_[(size_t) l], {}, /*mapped=*/false);
            for (int l = s_.diag_tier_pin_layers; l < n_layers_; ++l) {
                ram_pins_[(size_t) l].capped = true;
                ram_pins_[(size_t) l].refused = "diag pin layer cap";
                ram_pins_[(size_t) l].lock_note = "none (kept pageable)";
            }
        } else if (ram_pins_.empty()) {
            ram_pins_ = core::pin_ram_spans(ram_allocations_, /*mapped=*/false);
        } else {
            for (size_t i = 0; i < ram_pins_.size(); ++i)
                if (!ram_pins_[i].registered_bytes && ram_pins_[i].refused.empty())
                    ram_pins_[i] = core::pin_ram(ram_allocations_[i], {}, false);
        }
        if (host_pinned)
            basalt::log::info(s_.area.c_str(), "RAM expert tier: %.2f GiB CUDA-pinned through host VMM", host_pinned / 1073741824.0);
        ++backing_epoch_;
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

// Unique homes keep the main card's original homes first, then take the RAM-head experts the old copy slots held.
// That preserves the hot GPU set while freeing the duplicate RAM places for file experts.
uint64_t ExpertTier::unique_swap_bytes(const core::policy::Homes& h) const {
    if (unique_swap_ <= 0) return 0;
    uint64_t sum = 0;
    if (place_off_.size() == (size_t) n_layers_ && unique_swap_places_.size() == (size_t) n_layers_) {
        for (int l = 0; l < n_layers_; ++l)
            for (int32_t p : unique_swap_places_[(size_t) l]) sum += place_cap(l, p);
        return sum;
    }
    // Before load_ram(): size the runway from the deepest ranks the base slots hold (set_base is uniform here).
    const std::vector<int64_t> counts = base_counts_for(h.main, /*allow_weighted=*/false);
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t bn = counts[(size_t) l];
        const int64_t take = std::min<int64_t>(unique_swap_, bn);
        for (int64_t i = 0; i < take; ++i)
            sum += (blob_bytes_at(l, ranked(l, (int) (bn - 1 - i))) + 255) / 256 * 256;
    }
    return sum;
}

void ExpertTier::reorder_unique_ranks(const core::policy::Homes& homes) {
    if (!uses_unique_homes() || unique_main_extra_ <= 0) return;
    const int base_main = unique_main_base_, extra = unique_main_extra_, peer = homes.peer;
    if (homes.main != base_main + extra || base_main + peer + extra > n_expert_) return;
    std::vector<int32_t> old((size_t) n_layers_ * n_expert_);
    for (int l = 0; l < n_layers_; ++l)
        for (int r = 0; r < n_expert_; ++r) old[(size_t) l * n_expert_ + r] = ranked(l, r);
    rank_.assign(old.size(), 0);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        size_t out = base;
        for (int r = 0; r < base_main; ++r) rank_[out++] = old[base + r];
        for (int r = 0; r < extra; ++r) rank_[out++] = old[base + base_main + peer + r];
        for (int r = 0; r < peer; ++r) rank_[out++] = old[base + base_main + r];
        for (int r = base_main + peer + extra; r < n_expert_; ++r) rank_[out++] = old[base + r];
    }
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

std::vector<int64_t> ExpertTier::ext_counts_for(int64_t ext_per_layer) const {
    if (ext_per_layer <= 0) return std::vector<int64_t>((size_t) n_layers_, 0);
    // When permanent GPU homes keep base_ uniform across layers, distribute elastic ext_ copy slots by
    // s_.layer_weights so total (base + ext) matches layer_slots() while giving every layer a dynamic LRU floor.
    bool same_blob = true;
    for (int l = 1; l < n_layers_; ++l)
        if (s_.layers[(size_t) l].blob_bytes != s_.layers[0].blob_bytes) { same_blob = false; break; }
    const bool weighted = s_.weight_home_copies && homes_.main > 0 && homes_.peer == 0 && homes_.file == 0 &&
                          peers_.empty() && !direct_vram_ssd_ && !s_.shared_pool && !any_per_expert() &&
                          cap_per_layer_ < 0 && !s_.diag_tier_frozen && s_.diag_tier_ram < 0 && s_.diag_tier_vram < 0 &&
                          same_blob && !s_.layer_weights.empty() && (int) s_.layer_weights.size() == n_layers_ &&
                          per_layer_ + ext_per_layer < n_expert_;
    if (!weighted) return std::vector<int64_t>((size_t) n_layers_, ext_per_layer);
    const int64_t min_ext = std::min<int64_t>(ext_per_layer, std::min<int64_t>(s_.top_k, 8));
    std::vector<int64_t> counts =
        core::policy::layer_slots(per_layer_ + ext_per_layer, s_.layer_weights, per_layer_ + min_ext, n_expert_);
    for (int l = 0; l < n_layers_; ++l) counts[(size_t) l] = std::max<int64_t>(0, counts[(size_t) l] - per_layer_);
    return counts;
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
    const std::vector<int64_t> counts = ext_counts_for(ext_per_layer);
    std::vector<SlotClass> cls;
    uint64_t total = core::ExpertCache::kReadPast;
    for (int l = 0; l < n_layers_; ++l) {
        plan_ext_classes(l, counts[(size_t) l], cls);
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
        for (const SlotClass& sc : cls) total += (uint64_t) sc.count * (shared_base() ? direct_capacity(sc.cap) : sc.cap);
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
    // Placement stamps each copy in profile order so prompt loans choose survivors by recency regardless of size;
    // a lead-copies tier stamps the hottest newest so a lend before any decode keeps them.
    int64_t want_all = 0, got_all = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t n = base_shares ? base_n(l) : (ext_lo_.empty() ? n_each : ext_n(l));
        const uint64_t top = lead_on_ ? tick_ + (uint64_t) std::max<int64_t>(n, 0) : 0;
        if (lead_on_) tick_ = top;
        int64_t placed = 0;
        for (int64_t r = 0; r < n_expert_ && placed < n; ++r) {
            const int e = ranked(l, (int) r);
            if (!pinned(l, e) || res_[(size_t) l * n_expert_ + e] >= 0) continue;
            const uint64_t stamp = lead_on_ ? core::policy::seed_stamp(top, placed) : 0;
            if (!place_with_reloc(l, e, homes_.main == 0, stamp)) { if (sized) continue; break; }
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
}  // namespace basalt::core
