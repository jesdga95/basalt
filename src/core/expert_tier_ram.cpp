// src/core/expert_tier_ram.cpp - the routed-expert tiers' RAM copies and route tables, the slot classes of a layer and
// the seeding of the base slots.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/region_copy.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "../kernels/cpu/sectors/async.hpp"

#include <cstdlib>
#include <mutex>
#include <cstring>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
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

bool ExpertTier::load_ram(core::LoadPlan& plan, std::string& err) {
    uint64_t max_blob = 0;
    for (const ExpertTierSpec::Layer& e : s_.layers) max_blob = std::max<uint64_t>(max_blob, e.blob_bytes);
    cover_ = homes_.ram;
    ram_.assign((size_t) n_layers_, nullptr);
    ram_idx_.assign((size_t) n_layers_ * n_expert_, -1);
    spare_.assign((size_t) n_layers_, -1);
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
    ram_compact_.assign((size_t) n_layers_, 0);
    ram_compact_span_.assign((size_t) n_layers_, 0);
    ram_compact_off_.assign((size_t) n_layers_ * n_expert_, 0);
    if (cover_ > 0) {
        for (int l = 0; l < n_layers_; ++l) {
            // When all RAM-homed experts of a v8 layer stay pinned in RAM with zero file spill, or the RAM tier also holds the
            // lead copies (layers differ in how many they hold, so one slab size would over-allocate), pack them
            // contiguously at their exact sizes (0 spare needed, saving ~35-45% RAM).
            // With homes_.main > 0, spare_[l] = -1 keeps GPU homes pinned while ext_ copies remain dynamic LRU.
            if ((has_per_expert(l) || lead_on_) && homes_.file == 0) {
                ram_compact_[(size_t) l] = 1;
                spare_[(size_t) l] = -1;
                uint64_t off = 0;
                for (int e = 0; e < n_expert_; ++e) {
                    const size_t idx = (size_t) l * n_expert_ + (size_t) e;
                    if (ram_idx_[idx] >= 0) {
                        ram_compact_off_[idx] = off;
                        off += blob_bytes_at(l, e);
                    }
                }
                ram_compact_span_[(size_t) l] = off;
            } else if (homes_.file == 0 && homes_.main == 0 && homes_.peer == 0) {
                // Pure copies-only with no file spill: no GPU home is ever evicted to RAM and no file refill occurs.
                spare_[(size_t) l] = -1;
            } else {
                spare_[(size_t) l] = cover_;   // one more RAM place per layer takes the experts on the move
            }
        }
    }
    ram_t0_ = std::chrono::steady_clock::now();
    ram_queued_ = true;
    // the layout: one span per layer, each with its swap spare (or exact bytes when spare_ is unused)
    ram_allocations_.resize((size_t) n_layers_);
    slack_ = std::getenv("LAB_LAND") != nullptr && homes_.main == 0 && homes_.file > 0 && peers_.empty() && !any_per_expert() ? 4096 : 0;
    uint64_t ram_total = 0;
    for (int l = 0; l < n_layers_; ++l) {
        if (cover_ <= 0) continue;
        const uint64_t extra_slot = spare_[(size_t) l] >= 0 ? 1 : 0;
        const uint64_t span = ram_compact_[(size_t) l]
                                  ? ram_compact_span_[(size_t) l]
                                  : ram_stride(l) * ((uint64_t) cover_ + extra_slot);
        ram_total += core::ram_padded(span);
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
        const uint64_t extra_slot = spare_[(size_t) l] >= 0 ? 1 : 0;
        const uint64_t span = ram_compact_[(size_t) l] ? ram_compact_span_[(size_t) l] : ram_stride(l) * ((uint64_t) cover_ + extra_slot);
        if (!ram_allocations_[(size_t) l].allocate(span, true, huge, all_devices, scope, card_slots)) {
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
    if (s_.mxfp4_sector_layers && !init_mxfp4_sectors(s_.mxfp4_sector_layers, err)) return false;
    if (!init_sparse_down(err)) return false;
    if (homes_.main == 0 && !seed_copies(0, /*base_shares=*/true)) {
        err = s_.name + ": failed to seed the VRAM expert tier";
        return false;
    }
    if (std::getenv("LAB_SPREAD") != nullptr && !spread(err)) return false;   // lab
    promoted_ = 0;
    if (!plan_ext(err) || !open_route(err)) return false;   // after the RAM tier is pinned: its registration takes VRAM too
    open_fetch_scratch();
    for (size_t c = 0; c < shares_.size(); ++c) tune_share(c);
    pool_open();   // lab
    guests_open();
    return true;
}

// Permute every RAM and main-card VRAM home expert's MXFP4 down matrix column-major once before seeding card copies
// so CPU, GPU decode, GPU ext promotions, and prompt staging share one layout with no per-transfer unpermute.
bool ExpertTier::init_sparse_down(std::string& err) {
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
    if (homes_.main > 0) {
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
    if (cover_ > 0) {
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
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (homes_.main > 0)
        basalt::log::info(s_.area.c_str(), "sparse column-major W_down: %d layers x (%d VRAM + %d RAM) experts permuted in %.2f s",
                          n_layers_, homes_.main, cover_, dt);
    else
        basalt::log::info(s_.area.c_str(), "sparse column-major W_down: %d layers x %d experts permuted in %.2f s",
                          n_layers_, n_expert_, dt);
    return true;
}

// Non-evicting flat byte-packed PCIe fetch scratch, allocated only from headroom left free AFTER base/ext VRAM slots
// are placed so it never evicts a permanent slot per layer. Before the first prompt loads prefill/cuBLAS modules,
// keeps free_floor_ + 192 MiB untouched; after reclaim() (modules already resident), keeps free_floor_ + 64 MiB.
// Double-buffered (2 banks + 2 events) when each bank can hold at least 4 max-size blobs; falls back to 1 bank (or off)
// rather than activating a tiny bank that would starve wide-window fetches.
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
    // lab: 12 words more: the thresholds and rows of set_care, the factors of set_row_waits, read on the card (a window's recorded graph would keep a kernel's own arguments for good)
    if (cudaMalloc((void**) &held_dev_, (n + 12) * 4) != cudaSuccess || cudaHostAlloc((void**) &held_pin_, (n + 12) * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc((void**) &route_counts_, 8 * 8) != cudaSuccess || cudaMemset(route_counts_, 0, 8 * 8) != cudaSuccess ||
        cudaMalloc((void**) &zero_row_, (size_t) s_.n_embd * 4) != cudaSuccess || cudaMemset(zero_row_, 0, (size_t) s_.n_embd * 4) != cudaSuccess ||
        cudaMemset(held_dev_, 0xff, n * 4) != cudaSuccess || cudaEventCreateWithFlags(&held_ev_, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = s_.name + ": cannot allocate the lossy routing flags' tables";
        return false;
    }
    held_pub_.assign(n, -1);
    if (lab_plan() && peers_.empty() && !any_per_expert()) {
        if (cudaMalloc((void**) &addr_dev_, n * 8) != cudaSuccess || cudaHostAlloc((void**) &addr_pin_, n * 8, cudaHostAllocPortable) != cudaSuccess ||
            cudaMemset(addr_dev_, 0, n * 8) != cudaSuccess) {
            cudaGetLastError();
            err = s_.name + ": cannot allocate the experts' addresses";
            return false;
        }
        slot_pub_.assign(n, -1);
    }
    route_tail_skip_ = s_.route_tail_skip;
    route_prior_ = s_.route_prior;
    return true;
}

bool ExpertTier::lab_plan() {
    static const bool on = [] { const char* v = std::getenv("LAB_PLAN"); return v != nullptr && v[0] == '1'; }();
    return on;
}

int ExpertTier::plan_care() {
    static const int v = [] { const char* e = std::getenv("LAB_PLAN_CARE"); return e != nullptr ? std::atoi(e) : 0; }();
    return v;
}

bool ExpertTier::waits_for_reads() const {
    // from 0.4 of a row's weight on hardly any expert is missing: one that is counts as a part of the processor's share. Below it the look ahead (LAB_GHOST), which
    // a planned window cannot do, is worth more than the launches ahead.
    constexpr float kRare = 0.4f;
    static const bool rare = [] { const char* v = std::getenv("LAB_WAIT"); return v != nullptr && std::atof(v) >= kRare && std::strchr(v, ',') == nullptr; }();
    // LAB_PLAN_CARE=1: a window with careful rows (numbers, marks: some three experts of it are waited for) is planned as well: half of a chat's windows have one, and without the plan they took
    // 48 ms instead of 27 (Dec 25). 2: its careful rows' experts in RAM all count in time, none a layer late.
    return !rare || (plan_care() == 0 && careful()) || (care_fast_ >= 0.0f && care_fast_ < kRare) || route_tail_skip_ <= 0;
}

void ExpertTier::publish_held(cudaStream_t stream) {
    if (held_dev_ == nullptr) return;
    cudaEventSynchronize(held_ev_);   // the last publish's copies have read the staging
    static const bool counts = std::getenv("LAB_AUTO") != nullptr;
    if (counts && counts_pin_ == nullptr && route_counts_ != nullptr && cudaHostAlloc((void**) &counts_pin_, 64, cudaHostAllocPortable) == cudaSuccess) std::memset(counts_pin_, 0, 64);
    if (counts_pin_ != nullptr) {
        const unsigned long long rows = (counts_pin_[0] - counts_was_[0]) / (unsigned long long) std::max(s_.top_k, 1), quick = counts_pin_[7] - counts_was_[7];
        if (counts_pin_[0] >= counts_was_[0] && counts_pin_[7] >= counts_was_[7] && rows > 0) {
            const double q = 1e-6 * (double) quick / (double) rows;
            quick_lost_ = quick_lost_ < 0.0 ? q : quick_lost_ + 0.1 * (q - quick_lost_);
        }
        std::memcpy(counts_was_, counts_pin_, 64);
        cudaMemcpyAsync(counts_pin_, route_counts_, 64, cudaMemcpyDeviceToHost, stream);   // the windows until now; read at the next one's start
    }
    if (addr_dev_ != nullptr && lands_late()) {   // lab: whatever has landed counts from this window on
        size_t still = 0;
        for (size_t i = 0; i < pending_.size(); ++i) {
            const Pending p = pending_[i];
            if (cudaEventQuery(events_[(size_t) p.event]) == cudaSuccess) apply(p);
            else pending_[still++] = p;
        }
        pending_.resize(still);
    }
    const size_t ne = (size_t) n_expert_;
    static const bool ram_counts = std::getenv("LAB_HELD_RAM") != nullptr;
    const bool flat = peers_.empty();
    if (flat) {   // lab: one card's tier: the whole table in one pass and one copy (30 KB)
        const size_t n = (size_t) n_layers_ * ne;
        const int32_t *const res = res_.data(), *const ram = ram_idx_.data();
        int32_t *const pin = held_pin_, *const pub = held_pub_.data();
        const int32_t in_ram = ram_counts && reads_.is_open() ? 1 : -1;
        int32_t differs = 0;
        for (size_t i = 0; i < n; ++i) {
            const int32_t v = res[i] >= 0 ? 0 : ram[i] >= 0 ? in_ram : -1;
            differs |= v ^ pub[i];
            pin[i] = pub[i] = v;
        }
        if (differs != 0) cudaMemcpyAsync(held_dev_, held_pin_, n * 4, cudaMemcpyHostToDevice, stream);
        if (addr_dev_ != nullptr) {
            int32_t moved = 0;
            for (size_t i = 0; i < n; ++i) moved |= res[i] ^ slot_pub_[i];
            if (moved != 0) {
                for (size_t i = 0; i < n; ++i) slot_pub_[i] = res[i], addr_pin_[i] = res[i] >= 0 ? (unsigned long long) slot_ptr(res[i]) : 0ull;
                cudaMemcpyAsync(addr_dev_, addr_pin_, n * 8, cudaMemcpyHostToDevice, stream);
            }
        }
    }
    for (int l = 0; !flat && l < n_layers_;) {
        // a run of layers that changed goes out in one copy
        const auto changed = [&](int layer) {
            bool c = false;
            int32_t* pin = held_pin_ + (size_t) layer * ne;
            int32_t* pub = held_pub_.data() + (size_t) layer * ne;
            for (int e = 0; e < n_expert_; ++e) {
                // lab: LAB_HELD_RAM=1: with the file as the last tier an expert in RAM counts as held too, so the lossy flags only
                // steer around experts that would have to be read from the drive
                static const bool ram_too = std::getenv("LAB_HELD_RAM") != nullptr;
                const int32_t v = held(layer, e) ? 0 : ram_too && reads_.is_open() && ram_idx_[(size_t) layer * ne + e] >= 0 ? 1 : -1;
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
    if (care_fast_ >= 0.0f) {
        const size_t at = (size_t) n_layers_ * ne;
        std::memcpy(held_pin_ + at, &care_fast_, 4), std::memcpy(held_pin_ + at + 1, &care_slow_, 4), std::memcpy(held_pin_ + at + 2, &care_rows_, 4);
        held_pin_[at + 3] = quick_ ? 1 : 0;
        std::memcpy(held_pin_ + at + 4, row_waits_, 32);
        cudaMemcpyAsync(held_dev_ + at, held_pin_ + at, by_row() ? 48 : 16, cudaMemcpyHostToDevice, stream);
    }
    cudaEventRecord(held_ev_, stream);
}

bool ExpertTier::see_learns() {
    static const bool on = [] { const char* v = std::getenv("LAB_SEE_LEARN"); return v != nullptr && std::atof(v) > 0; }();
    return on;
}

bool ExpertTier::by_row() {
    static const bool on = [] { const char* v = std::getenv("LAB_ROW_WAIT"); return v != nullptr && v[0] == '1'; }();
    return on;
}

kernels::ResidentTabs ExpertTier::held_tabs(int layer) const {
    kernels::ResidentTabs t;
    if (held_dev_ != nullptr) t.add(held_dev_ + (size_t) layer * n_expert_);
    static const float ram = std::getenv("LAB_RAM_SHARE") != nullptr ? (float) std::atof(std::getenv("LAB_RAM_SHARE")) : 1.f;   // lab
    t.ram = ram;
    // lab: LAB_WAIT=x[,x...]: a missing expert is waited for from this part of its token's weight on (one for all layers, or one
    // for each layer of the model); with --route-tail-skip on
    static const std::vector<float> wait = [] {
        std::vector<float> v;
        for (const char* p = std::getenv("LAB_WAIT"); p != nullptr && *p != 0;) {
            char* end = nullptr;
            v.push_back(std::strtof(p, &end));
            p = *end == ',' ? end + 1 : nullptr;
        }
        return v;
    }();
    static const float wait_ram = std::getenv("LAB_WAIT_RAM") != nullptr ? (float) std::atof(std::getenv("LAB_WAIT_RAM")) : 0.f;   // lab: the same for experts in RAM
    t.wait_ram = wait_ram;
    static const float care_ram = std::getenv("LAB_CARE_RAM") != nullptr ? (float) std::atof(std::getenv("LAB_CARE_RAM")) : 0.f;   // lab: ... in the rows with care (LAB_CARE_IDS), where otherwise all of RAM's count
    t.care_ram = care_ram;
    static const int ram_most = std::getenv("LAB_RAM_MOST") != nullptr ? std::atoi(std::getenv("LAB_RAM_MOST")) : 0;   // lab: with LAB_RAM_UNDER=part
    static const float ram_under = std::getenv("LAB_RAM_UNDER") != nullptr ? (float) std::atof(std::getenv("LAB_RAM_UNDER")) : 0.f;
    t.ram_most = ram_most, t.ram_under = ram_under;
    static const float card_under = std::getenv("LAB_CARD_UNDER") != nullptr ? (float) std::atof(std::getenv("LAB_CARD_UNDER")) : 0.f;
    t.card_under = card_under;
    static const float wait_draft = std::getenv("LAB_WAIT_DRAFT") != nullptr ? (float) std::atof(std::getenv("LAB_WAIT_DRAFT")) : 0.f;   // lab: for the drafts' rows (1: they never wait)
    t.wait_draft = wait_draft;
    if (!wait.empty()) t.wait = wait[std::min(wait.size() - 1, (size_t) (std::max(s_.profile_layer_lo, 0) + layer))];
    static const bool auto_on = std::getenv("LAB_AUTO") != nullptr;
    static const float ram_calm = std::getenv("LAB_AUTO_RAM") != nullptr ? (float) std::atof(std::getenv("LAB_AUTO_RAM")) : 0.12f;
    if (auto_on && !wait.empty()) t.ram_calm = ram_calm, t.quick_wait = t.wait;
    if (care_fast_ >= 0.0f && held_dev_ != nullptr) t.wait = 1.0f, t.wait_draft = 0.0f, t.live = held_dev_ + (size_t) n_layers_ * n_expert_, t.by_row = by_row(), t.heavy = see_learns() ? 0.2f : 0.0f;
    return t;
}

bool ExpertTier::spread(std::string& err) {
    if (homes_.file == 0 || !reads_.is_open() || direct_vram_ssd_ || !peers_.empty() || homes_.main > 0 || !base_cap_.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    int64_t n_read = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        if (!cuda_pinned(l)) continue;
        const int on_card = (int) std::min<int64_t>(live_n(l), n_expert_);
        const auto rank_e = [&](int k) { return (size_t) ranked(l, k); };
        // reads `want` into the places of experts the card holds as well (or, failing that, of the last ones of the order), as many as there are
        const auto fetch = [&](std::vector<int32_t>& want) {
            std::vector<int32_t> free_e;
            for (int k = n_expert_ - 1; k >= 0; --k)
                if (const size_t e = rank_e(k); ram_idx_[base + e] >= 0 && res_[base + e] >= 0) free_e.push_back((int32_t) e);
            const size_t n = std::min({want.size(), free_e.size(), (size_t) 48});
            std::vector<FileReads::Blob> b;
            for (size_t i = 0; i < n; ++i) {
                const int32_t e = want[i], v = free_e[i], place = ram_idx_[base + v];
                ram_idx_[base + v] = -1;
                ram_idx_[base + e] = place;
                b.push_back({blob_off_at(l, e), blob_bytes_at(l, e), place_ptr(l, place, e), nullptr, slack_ > 0});
            }
            if (b.empty()) return false;
            reads_.start(b);
            if (!reads_.wait(err)) {
                for (size_t i = 0; i < n; ++i) ram_idx_[base + want[i]] = -1;
                return false;
            }
            n_read += (int64_t) n;
            want.erase(want.begin(), want.begin() + (ptrdiff_t) n);
            return true;
        };
        std::vector<int32_t> card, ram;
        for (int k = 0; k < on_card; ++k)
            if (res_[base + rank_e(k)] < 0) card.push_back((int32_t) rank_e(k));
        while (!card.empty()) {
            std::vector<int32_t> now;
            for (int32_t e : card)
                if (pinned(l, e)) now.push_back(e);
            if (now.empty()) {
                const std::vector<int32_t> before = card;
                if (!fetch(card)) break;
                now.assign(before.begin(), before.begin() + (ptrdiff_t) (before.size() - card.size()));
            } else {
                std::erase_if(card, [&](int32_t e) { return pinned(l, e); });
            }
            bool room = true;
            for (int32_t e : now) room = room && bulk_place(l, e, 0);
            if (!finish_bulk()) { err = s_.name + ": failed to spread the experts"; return false; }
            if (!room) break;
        }
        for (int k = on_card; k < n_expert_ && (int) ram.size() < cover_; ++k)
            if (const size_t e = rank_e(k); res_[base + e] < 0) ram.push_back((int32_t) e);
        std::erase_if(ram, [&](int32_t e) { return pinned(l, e); });
        while (!ram.empty() && fetch(ram)) {}
        if (!err.empty()) return false;
        for (int k = std::min(n_expert_, on_card + cover_) - 1; k >= 0; --k) stamp_[base + rank_e(k)] = ++tick_;
    }
    int64_t held = 0;
    for (size_t i = 0; i < res_.size(); ++i) held += res_[i] >= 0 || ram_idx_[i] >= 0;
    basalt::log::info(s_.area.c_str(), "lab spread: %lld experts read in %.1f s; %.1f of %d a layer at hand, %d%% of them twice", (long long) n_read,
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), (double) held / n_layers_, n_expert_,
                      (int) (100 * (slots() + (int64_t) cover_ * n_layers_ - held) / std::max<int64_t>(held, 1)));
    return true;
}

// The RAM tier's experts have landed (the pass's pinned staging is freed by then): its spans are pinned.
bool ExpertTier::land_ram(std::string& err) {
    if (!ram_queued_) return true;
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
    for (int l = 0; l < n_layers_; ++l)
        loaded_bytes += (!ram_compact_.empty() && ram_compact_[(size_t) l])
                            ? ram_compact_span_[(size_t) l]
                            : s_.layers[(size_t) l].blob_bytes * (uint64_t) cover_;
    basalt::log::info(s_.area.c_str(), "RAM expert tier %.1f GiB (%d of %d experts per layer) loaded in %.1f s",
                 (double) loaded_bytes / 1073741824.0, cover_, n_expert_, s);
    return true;
}

int ExpertTier::ranked(int layer, int r) const {
    return rank_.empty() ? r : rank_[(size_t) layer * n_expert_ + r];
}

// The routing order from the profile file: per layer, the order its pairs come in.  A tier that owns a SLICE of the
// model's layers (ExpertTierSpec::profile_*, a gpu-mode split card) reads the full profile and keeps the ranking of
// its own layers - the same slice core::build_expert_rank applies in the CPU unit tests.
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

// lab: LAB_ORDER_SAVE=file: what this run's chats used is what the next start loads first (--expert-profile file): of each layer the experts on the card by what they were worth of late, then
// RAM's, then the rest in the order this start had. The two cards' tiers write one file between them. A run of a few tokens leaves the file as it is.
void ExpertTier::save_order() const {
    static const std::string path = [] { const char* v = std::getenv("LAB_ORDER_SAVE"); return std::string(v != nullptr ? v : ""); }();
    if (path.empty() || token_ < 400 || (sq_.empty() && hot_.empty()) || res_.empty() || ram_idx_.empty()) return;
    static std::mutex mu;
    static std::vector<std::pair<int32_t, int32_t>> all;
    const int total = s_.profile_layers > 0 ? s_.profile_layers : n_layers_, lo = s_.profile_layers > 0 ? s_.profile_layer_lo : 0;
    const std::lock_guard<std::mutex> lk(mu);
    for (int l = 0; l < n_layers_; ++l) {
        std::vector<std::pair<float, int32_t>> order;   // the key falls: 2 to 3 on the card, 1 to 2 in RAM, 0 to 1 nowhere
        float most = 1e-9f;
        const size_t base = (size_t) l * n_expert_;
        for (int e = 0; e < n_expert_; ++e) most = std::max(most, worth(base + e));
        for (int r = 0; r < n_expert_; ++r) {
            const int e = ranked(l, r);
            order.push_back({(res_[base + e] >= 0 ? 2.0f : ram_idx_[base + e] >= 0 ? 1.0f : 0.0f) + 0.999f * worth(base + e) / most, e});
        }
        std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& o : order) all.push_back({(int32_t) (lo + l), o.second});
    }
    if (all.size() < (size_t) total * n_expert_) return;
    std::string err;
    if (all.size() > (size_t) total * n_expert_ || !core::write_expert_profile(path, total, n_expert_, all, err))
        basalt::log::warn(s_.area.c_str(), "lab: the order of the experts was not saved: %s", err.empty() ? "layers came twice" : err.c_str());
    else basalt::log::info(s_.area.c_str(), "lab: the order of the experts is saved to %s", path.c_str());
    all.clear();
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
    // for both the top-N profile prefix and the top-100 density (with +1 slack, floor 2 on the largest class when
    // N < n_expert_ for domain shift).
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

// The ext_ arena's classes mirror plan_layer_classes, but over the experts beyond the permanently pinned homes_.main:
// ext_ is the dynamic LRU cache for [rank_off, n_expert_), so its Hall condition counts only those ranks.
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
    if (homes_.peer == 0 || spare_[(size_t) layer] < 0) return false;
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
    const int32_t place = spare_[(size_t) layer];
    spare_[(size_t) layer] = -1;
    const uint64_t slot_stride = s_.layers[(size_t) layer].blob_bytes;
    const int32_t out_e = peer_owner_[(size_t) slot];
    const uint64_t in_bytes = blob_bytes_at(layer, e);
    const uint64_t out_bytes = out_e >= 0 ? blob_bytes_at(layer, out_e) : slot_stride;
    // `slot` is global (peer_owner_'s); the card is told its own number for it
    const int rank = (int) (slot - (int64_t) layer * homes_.peer);
    const int32_t local = peer_local_of(layer, rank);
    peer_moves_.push_back({layer, e, out_e, local, place, ram_[(size_t) layer] + (size_t) place * slot_stride, src,
                           in_bytes, out_bytes});
    peer_moves_.back().card = peer_card_of(layer, rank);
    peer_owner_[(size_t) slot] = e;
    ++promoted_;
    return true;
}

void ExpertTier::rebalance_peer(int layer, const int32_t* ids, int k) {
    if (s_.diag_tier_frozen || peers_.empty() || homes_.peer == 0 || homes_.main != 0 || homes_.file != 0) return;
    if (lead_on_ || has_per_expert(layer) || !cuda_pinned(layer) || spare_[(size_t) layer] < 0) return;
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
    const int32_t place = spare_[(size_t) layer];
    spare_[(size_t) layer] = -1;
    const int rank = (int) (slot - (int64_t) layer * homes_.peer);
    const int32_t local = peer_local_of(layer, rank);
    peer_moves_.push_back({layer, hot_m, out_e, local, place, ram_[(size_t) layer] + (size_t) place * slot_stride,
                           ram_ptr(layer, hot_m), slot_stride, slot_stride});
    peer_moves_.back().card = peer_card_of(layer, rank);
    peer_owner_[(size_t) slot] = hot_m;
    ema_main_[(size_t) layer] = std::max(0.0f, ema_main_[(size_t) layer] - 1.0f);
    ema_peer_[(size_t) layer] += 1.0f;
    ++promoted_;
}
}  // namespace basalt::core
