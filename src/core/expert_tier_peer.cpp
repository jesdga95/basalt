// src/core/expert_tier_peer.cpp - peer placement at startup and exchanges during decode.
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/core/ram_load.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

int ExpertTier::peer_compact_count(OpenProbe& p, const std::vector<int>& rank_offset) const {
    if (!p.any_per_expert || peers_.empty()) return 0;
    if (p.ranked_bytes.empty()) {
        p.ranked_bytes.resize((size_t) n_layers_);
        for (int l = 0; l < n_layers_; ++l) {
            p.ranked_bytes[(size_t) l].resize((size_t) n_expert_);
            for (int r = 0; r < n_expert_; ++r) p.ranked_bytes[(size_t) l][(size_t) r] = blob_bytes_at(l, ranked(l, r));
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
    const uint64_t fetch_need = (uint64_t) core::policy::kPeerFetchSlots * p.max_blob;
    std::vector<uint64_t> base_res(eff_room.size(), 0);
    std::vector<uint64_t> fetch_res(eff_room.size(), 0);
    for (size_t c = 0; c < eff_room.size(); ++c) {
        base_res[c] = ((uint64_t) std::max(s_.peer_reserve_for(c), 0) << 20) + peer_prefill_keep(peer_init_room_[c]);
        fetch_res[c] = base_res[c] + fetch_need;
    }
    int n = core::policy::compact_peer_slots(blocks_, p.ranked_bytes, rank_offset, eff_room, fetch_res, n_expert_);
    if (n <= 0) n = core::policy::compact_peer_slots(blocks_, p.ranked_bytes, rank_offset, eff_room, base_res, n_expert_);
    return n;
}

// Second card `card` (1 = the first): its plain slots, then its prompt share's buffers, before the slots are sized.
bool ExpertTier::peer_card(size_t card, int device, std::string& err) {
    auto is_exl3_or_stq = [](int t) { return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t); };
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

// Expert Release/Reload over peer specialist tiers. The release path drops each peer's expert cache segments and
// leaves the experts in their source (RAM copy or mapped pack); reload maps the cache and keeps pulling them back
// from that same source. Both are generic over the peer list, so a future main-card tier can use the same protocol.
namespace {
int64_t peer_experts_resident(const core::PeerExperts& p) {
    int64_t n = 0;
    for (int32_t slot : p.residency())
        if (slot >= 0) ++n;
    return n;
}

// ExpertTier's open_plain peer has no ExpertSource pointer of its own: its experts were placed by the tier from
// the pack file / RAM. Give wake() a small source over the tier's own file offsets and RAM copies.
class TierReloadSource final : public core::ExpertSource {
public:
    std::function<const uint8_t*(int64_t, int64_t)> blob_fn;
    std::function<uint64_t(int64_t, int64_t)> bytes_fn;
    std::function<bool(int64_t, int64_t, int&, uint64_t&)> extent_fn;
    const uint8_t* blob(int64_t l, int64_t e) override { return blob_fn ? blob_fn(l, e) : nullptr; }
    uint64_t blob_bytes(int64_t l, int64_t e) const override { return bytes_fn ? bytes_fn(l, e) : 0; }
    bool file_extent(int64_t l, int64_t e, int& fd, uint64_t& off) const override {
        return extent_fn ? extent_fn(l, e, fd, off) : false;
    }
};
}  // namespace

bool ExpertTier::ensure_peer_file_view(std::string& err) {
    if (file_.data() != nullptr) return true;
    platform::MappedFile mf;
    if (s_.fd >= 0) {
        auto mapped = platform::MappedFile::open_ro_fd(s_.fd, s_.path, &err);
        if (!mapped) return false;
        mf = std::move(*mapped);
    } else {
        auto mapped = platform::MappedFile::open_ro(s_.path, &err);
        if (!mapped) return false;
        mf = std::move(*mapped);
    }
    file_ = std::move(mf);
    platform::ram_guard_reclaim_view(file_.data(), file_.size());
    peer_file_view_ = true;
    return true;
}

void ExpertTier::drop_peer_file_view() {
    if (!peer_file_view_) return;
    file_.reset();
    peer_file_view_ = false;
}

bool ExpertTier::peer_experts_released() const {
    if (peers_.empty()) return false;
    for (const auto& p : peers_)
        if (!p || !p->asleep()) return false;
    return true;
}

const uint8_t* ExpertTier::released_blob(int layer, int e) const {
    if (rel_idx_.empty() || layer < 0 || layer >= n_layers_ || e < 0 || e >= n_expert_) return nullptr;
    const int32_t i = rel_idx_[(size_t) layer * (size_t) n_expert_ + (size_t) e];
    if (i < 0 || (size_t) i >= rel_blobs_.size() || rel_blobs_[(size_t) i].empty()) return nullptr;
    return rel_blobs_[(size_t) i].data();
}

bool ExpertTier::release_peer_experts(int gpu, int64_t release_bytes, int64_t warm_bytes, int64_t& bytes,
                                      int64_t& experts, std::string& err) {
    bytes = 0;
    experts = 0;
    if (peers_.empty()) {
        err = s_.name + ": no peer expert tier to release";
        return false;
    }
    // If every matching peer already has released slots this is an idempotent release.
    bool matched = false, any_awake = false;
    for (size_t c = 0; c < peers_.size(); ++c) {
        core::PeerExperts& p = *peers_[c];
        if (gpu >= 0 && p.device() != gpu) continue;
        matched = true;
        any_awake = any_awake || (!p.asleep() && !p.has_released());
    }
    if (!matched) {
        err = s_.name + ": no peer expert tier on GPU " + std::to_string(gpu);
        return false;
    }
    if (!any_awake) return true;
    // A pack whose experts were all RAM/GPU-backed has no mapped file view (homes_.file == 0). Released peer experts
    // become CPU file reads, so open the view now; without it blob_of() returns nullptr + offset.
    if (!ensure_peer_file_view(err)) return false;

    // Plan each peer's resident prefix that stays in VRAM. Only slots at/after keep_slots are released and eligible
    // for the optional warm host copy.
    struct Cand {
        int64_t flat = 0;
        size_t peer = 0;
        int32_t slot = -1;
        uint64_t bytes = 0;
        uint64_t stamp = 0;
    };
    std::vector<Cand> candidates;
    std::vector<int64_t> keep_slots(peers_.size(), 0);
    std::vector<int64_t> release_bytes_peer(peers_.size(), 0);
    for (size_t c = 0; c < peers_.size(); ++c) {
        core::PeerExperts& p = *peers_[c];
        if (gpu >= 0 && p.device() != gpu) continue;
        if (p.asleep() || p.has_released()) continue;
        p.apply_pending(true);
        const int64_t rb = release_bytes < 0 ? p.cache().mapped_bytes() : release_bytes;
        int64_t ks = 0, kb = 0;
        if (!p.partial_release_plan(rb, ks, kb, err)) return false;
        keep_slots[c] = ks;
        release_bytes_peer[c] = rb;
        const auto& res = p.residency();
        for (size_t i = 0; i < res.size(); ++i) {
            if (res[i] < 0 || (int64_t) (int32_t) i < ks) continue;
            const int l = (int) (i / (size_t) n_expert_), e = (int) (i % (size_t) n_expert_);
            candidates.push_back({(int64_t) i, c, res[i], blob_bytes_at(l, e), stamp_.empty() ? 0 : stamp_[i]});
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const Cand& a, const Cand& b) {
        if (a.stamp != b.stamp) return a.stamp > b.stamp;
        return a.flat < b.flat;
    });
    rel_idx_.assign((size_t) n_layers_ * (size_t) n_expert_, -1);
    rel_blobs_.clear();
    rel_bytes_.clear();
    std::vector<size_t> released_peers;
    const uint64_t reserve = platform::ram_reserve();
    uint64_t warm_cap = UINT64_MAX;
    if (platform::HostMemory hm; platform::host_available_memory(hm)) {
        const uint64_t room = platform::ram_usable(hm, core::plan_reserve(reserve), false);
        warm_cap = room > (512ull << 20) ? room - (512ull << 20) : 0;
    }
    const int64_t cap_i = (int64_t) std::min<uint64_t>(warm_cap, (uint64_t) std::numeric_limits<int64_t>::max());
    int64_t budget = warm_bytes < 0 ? cap_i : std::min<int64_t>(warm_bytes, cap_i);
    for (const Cand& c : candidates) {
        if ((int64_t) c.bytes > budget) continue;
        std::vector<uint8_t> buf;
        try {
            buf.resize((size_t) c.bytes);
        } catch (const std::bad_alloc&) {
            err = s_.name + ": not enough host memory to keep released peer experts warm";
            break;
        }
        if (!peers_[c.peer]->copy_slot_to_host(c.slot, buf.data(), c.bytes, err)) {
            err = s_.name + ": " + err;
            rel_idx_.clear();
            rel_blobs_.clear();
            rel_bytes_.clear();
            return false;
        }
        rel_idx_[(size_t) c.flat] = (int32_t) rel_blobs_.size();
        rel_blobs_.push_back(std::move(buf));
        rel_bytes_.push_back(c.bytes);
        budget -= (int64_t) c.bytes;
    }

    auto make_source = [&](TierReloadSource& source) {
        source.blob_fn = [this](int64_t l, int64_t e) -> const uint8_t* {
            if (const uint8_t* r = released_blob((int) l, (int) e)) return r;
            if (const uint8_t* r = ram_blob((int) l, (int) e)) return r;
            if (file_.data() != nullptr) return blob_of((int) l, (int) e);
            return host_blob((int) l, (int) e);
        };
        source.bytes_fn = [this](int64_t l, int64_t e) -> uint64_t { return blob_bytes_at((int) l, (int) e); };
        source.extent_fn = [this](int64_t l, int64_t e, int& fd, uint64_t& off) -> bool {
            if (released_blob((int) l, (int) e) || s_.fd < 0) return false;
            fd = s_.fd;
            off = blob_off_at((int) l, (int) e);
            return true;
        };
    };

    auto rollback = [&]() {
        std::string re;
        for (size_t c : released_peers) {
            if (!peers_[c]) continue;
            TierReloadSource source;
            make_source(source);
            if (!peers_[c]->wake(re, nullptr, &source) || !peers_[c]->wake_wait(re))
                err += "; reload rollback failed: " + re;
        }
        rel_idx_.clear();
        rel_blobs_.clear();
        rel_bytes_.clear();
    };
    for (size_t c = 0; c < peers_.size(); ++c) {
        core::PeerExperts& p = *peers_[c];
        if (gpu >= 0 && p.device() != gpu) continue;
        if (p.asleep() || p.has_released()) continue;
        const int64_t ks = keep_slots[c];
        const auto& res = p.residency();
        int64_t n = 0;
        for (size_t i = 0; i < res.size(); ++i)
            if (res[i] >= 0 && (int64_t) (int32_t) i >= ks) ++n;
        TierReloadSource release_source;
        make_source(release_source);
        int64_t rel = 0;
        if (!p.release_partial(release_bytes_peer[c], &release_source, rel, err)) {
            rollback();
            return false;
        }
        bytes += rel;
        experts += n;
        released_peers.push_back(c);
    }
    peer_hits_ = 0;   // released peer slots no longer serve lookups; drop the historical peer share
    return true;
}

bool ExpertTier::reload_peer_experts(int gpu, int64_t& bytes, int64_t& experts, std::string& err) {
    bytes = 0;
    experts = 0;
    if (peers_.empty()) {
        err = s_.name + ": no peer expert tier to reload";
        return false;
    }
    bool matched = false;
    for (size_t c = 0; c < peers_.size(); ++c) {
        core::PeerExperts& p = *peers_[c];
        if (gpu >= 0 && p.device() != gpu) continue;
        matched = true;
        if (!p.has_released()) continue;
        TierReloadSource source;
        source.blob_fn = [this](int64_t l, int64_t e) -> const uint8_t* {
            if (const uint8_t* r = released_blob((int) l, (int) e)) return r;
            if (const uint8_t* r = ram_blob((int) l, (int) e)) return r;
            if (file_.data() != nullptr) return blob_of((int) l, (int) e);
            return host_blob((int) l, (int) e);
        };
        source.bytes_fn = [this](int64_t l, int64_t e) -> uint64_t {
            return blob_bytes_at((int) l, (int) e);
        };
        source.extent_fn = [this](int64_t l, int64_t e, int& fd, uint64_t& off) -> bool {
            if (released_blob((int) l, (int) e) || s_.fd < 0) return false;
            fd = s_.fd;
            off = blob_off_at((int) l, (int) e);
            return true;
        };
        if (!p.wake(err, nullptr, &source) || !p.wake_wait(err)) {
            err = s_.name + ": Expert Reload could not restore the peer tier (VRAM may be in use by another program); "
                  "the experts remain released and serving continues from host RAM or the pack. Free VRAM and retry. Detail: " + err;
            return false;
        }
        bytes += p.cache().mapped_bytes();
        experts += peer_experts_resident(p);
    }
    if (!matched) {
        err = s_.name + ": no peer expert tier on GPU " + std::to_string(gpu);
        return false;
    }
    rel_idx_.clear();
    rel_blobs_.clear();
    rel_bytes_.clear();
    drop_peer_file_view();
    return true;
}

bool ExpertTier::peer_slot_busy(int layer, int card, int32_t local_slot) const {
    for (const PeerMove& m : peer_moves_)
        if (m.layer == layer && m.card == card && m.slot == local_slot) return true;
    return false;
}

bool ExpertTier::peer_layer_busy(int layer) const {
    for (const PeerMove& m : peer_moves_)
        if (m.layer == layer) return true;
    return false;
}

int32_t ExpertTier::oldest_peer_slot(int layer, uint64_t& best_stamp, uint16_t& best_looks,
                                     uint64_t need_bytes, bool exact_size) const {
    const size_t base = (size_t) layer * n_expert_;
    int32_t slot = -1;
    best_stamp = ~0ull;
    best_looks = std::numeric_limits<uint16_t>::max();
    const int64_t lo = (int64_t) layer * homes_.peer;
    for (int64_t s = lo; s < lo + homes_.peer; ++s) {
        const int32_t po = peer_owner_[(size_t) s];
        if (po < 0) continue;
        const int rank = (int) (s - lo);
        const int card = peer_card_of(layer, rank);
        if (card < 0 || (size_t) card >= peers_.size() || !peers_[(size_t) card]->has(layer, po)) continue;
        const uint64_t st = stamp_[base + po];
        if (st == tick_) continue;
        if (peer_slot_busy(layer, card, peer_local_of(layer, rank))) continue;
        if (exact_size) {
            if ((size_t) s >= peer_slot_bytes_.size() || peer_slot_bytes_[(size_t) s] != need_bytes ||
                blob_bytes_at(layer, po) != need_bytes)
                continue;
        }
        if (vram_by_use()) {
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
    if (any_peer_asleep()) return false;
    const bool exact_peer = exact_places(layer) || (peer_compact_ && has_per_expert(layer));
    if (homes_.peer == 0 || lead_on_ || (exact_peer && !home_swaps_) || ram_in_flight(layer, e))
        return false;
    const uint64_t need = blob_bytes_at(layer, e);
    if (tiered_ram(layer) ? max_home_place_cap(layer) == 0 : free_place(layer, need) < 0)
        return false;
    // On exact-size compact peer tiers, cap concurrent peer home swaps so a slower peer PCIe link stays hidden
    // behind the decode window, using a round-robin layer gate when the cap is hit so later layers are never starved.
    constexpr size_t kMaxPeerMoves = 6;
    if (exact_peer && !peer_gate_.allow(layer, n_layers_, peer_moves_.size(), kMaxPeerMoves, peer_layer_busy(layer)))
        return false;
    uint64_t oldest = ~0ull;
    uint16_t best_looks = 0;
    const int32_t slot = oldest_peer_slot(layer, oldest, best_looks, need, exact_peer);
    if (slot < 0) return false;
    const size_t base = (size_t) layer * n_expert_;
    // Fill dead startup peer slots (best_looks == 0) at normal admit_margin, but on compact peer tiers require
    // +1 extra look margin before evicting an already-warm peer home over a slower peer PCIe link.
    const int peer_margin = s_.admit_margin + (exact_peer && best_looks > 0 ? 1 : 0);
    if (s_.admit_margin > 0 && vram_by_use() && (int) looks_[base + e] < (int) best_looks + peer_margin)
        return false;
    uint64_t on_main = ~0ull;
    const int32_t main_slot = oldest_slot(layer, /*homes_too=*/true, on_main, need);
    const bool has_main = main_slot >= 0 && on_main != tick_;
    if (has_main && owner_[(size_t) main_slot] < 0) return false;   // fill a free main slot before evicting a peer home
    const int32_t main_owner = has_main ? owner_[(size_t) main_slot] : -1;
    const uint16_t main_looks = (main_owner >= 0 && vram_by_use()) ? looks_[base + main_owner] : 0;
    const bool main_can_admit =
        has_main && !(s_.admit_margin > 0 && vram_by_use() && (int) looks_[base + e] < (int) main_looks + s_.admit_margin);
    if (!exact_peer || main_can_admit) {
        // Keep hot experts on the faster main card (L1) unless bandwidth- and load-aware policy prefers the peer.
        // On compact peer tiers, when main cannot admit (main's victims are all too warm), still allow L2 overflow
        // into cold peer slots so total GPU hit rate stays maximized instead of dropping warm experts to CPU/RAM.
        double main_gbps = 0.0, peer_gbps = 0.0;
        const bool uniform = !has_per_expert(layer);
        if (uniform || exact_peer) peer_bandwidths(layer, main_gbps, peer_gbps);
        const float em = ema_main_.empty() ? 0.0f : ema_main_[(size_t) layer];
        const float ep = ema_peer_.empty() ? 0.0f : ema_peer_[(size_t) layer];
        const bool bw_known = main_gbps > 0.0 && peer_gbps > 0.0;
        if (!core::policy::prefer_peer_promotion(oldest, on_main, has_main, main_gbps, peer_gbps, em, ep,
                                                 /*uniform_blobs=*/uniform || (exact_peer && bw_known)))
            return false;
    }
    const int32_t out_e = peer_owner_[(size_t) slot];
    if (out_e < 0) return false;
    const uint64_t in_bytes = need;
    const uint64_t out_bytes = blob_bytes_at(layer, out_e);
    if (exact_peer && (in_bytes != out_bytes || out_bytes != peer_slot_bytes_[(size_t) slot]))
        return false;
    const int32_t place = take_home_place(layer, e, out_bytes);
    if (place < 0) return false;   // nowhere for the peer's home to go: it stays
    // `slot` is global (peer_owner_'s); the card is told its own number for it
    const int rank = (int) (slot - (int64_t) layer * homes_.peer);
    const int32_t local = peer_local_of(layer, rank);
    peer_moves_.push_back({layer, e, out_e, local, place, place_ptr(layer, place), src, in_bytes, out_bytes});
    peer_moves_.back().card = peer_card_of(layer, rank);
    peer_owner_[(size_t) slot] = e;
    ++promoted_;
    ++promoted_peer_;
    return true;
}

void ExpertTier::rebalance_peer(int layer, const int32_t* ids, int k) {
    if (any_peer_asleep()) return;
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
        const uint16_t lv = vram_by_use() ? looks_[base + e] : 1;
        if (hot_m < 0 || lv > hot_looks) { hot_m = e; hot_looks = lv; }
    }
    uint64_t oldest = ~0ull;
    uint16_t best_looks = 0;
    const int32_t slot = hot_m >= 0 ? oldest_peer_slot(layer, oldest, best_looks) : -1;
    if (slot < 0 || (vram_by_use() && best_looks > hot_looks)) return;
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

void ExpertTier::upgrade_peer_to_main(int layer, const int32_t*, int) {
    if (any_peer_asleep()) return;
    if (s_.diag_tier_frozen || peers_.empty() || homes_.peer == 0 || homes_.main == 0 || homes_.file != 0 ||
        lead_on_ || !cuda_pinned(layer) || !vram_by_use())
        return;
    const bool exact_peer = exact_places(layer) || (peer_compact_ && has_per_expert(layer));
    if (!exact_peer || !home_swaps_) return;
    const uint32_t obs = ema_obs_[(size_t) layer];
    if (obs < 16u || (obs & 7u) != 0u) return;
    constexpr size_t kMaxPeerMoves = 6;
    if (peer_layer_busy(layer) || peer_moves_.size() >= kMaxPeerMoves) return;
    double main_gbps = 0.0, peer_gbps = 0.0;
    peer_bandwidths(layer, main_gbps, peer_gbps);
    if (main_gbps <= 0.0 || peer_gbps <= 0.0 || peer_gbps >= main_gbps) return;
    const double ratio = std::clamp(peer_gbps / main_gbps, 0.1, 4.0);
    const double em = (double) ema_main_[(size_t) layer];
    const double ep = (double) ema_peer_[(size_t) layer];
    const double tot = em + ep;
    const double lm = em + std::max(core::policy::kPeerMainLoadOffset, tot * core::policy::kPeerMainLoadFrac);
    const double lp = ep / ratio;
    if (lp <= lm * 1.15) return;   // peer is not meaningfully overloaded on this layer
    const size_t base = (size_t) layer * n_expert_;
    const int64_t lo = (int64_t) layer * homes_.peer;
    const int min_margin = std::max(s_.admit_margin, 2) + 4;   // strong hysteresis (+6 looks) to upgrade only mega-hot experts
    // Scan idle peer slots (stamp_ != tick_) so the evicted slot is guaranteed untouched by this tick's peer compute.
    int best_e = -1;
    int32_t best_slot = -1;
    int best_gain = 0;
    for (int64_t s = lo; s < lo + homes_.peer; ++s) {
        const int e = peer_owner_[(size_t) s];
        if (e < 0 || e >= n_expert_ || stamp_[base + e] == tick_ || res_[base + e] >= 0 || ram_in_flight(layer, e))
            continue;
        const int lv_e = (int) looks_[base + e];
        if (lv_e < min_margin) continue;
        const int rank = (int) (s - lo);
        const int card = peer_card_of(layer, rank);
        const int32_t local = peer_local_of(layer, rank);
        if (peer_slot_busy(layer, card, local) || !peers_[(size_t) card]->has(layer, e)) continue;
        const uint64_t sz = blob_bytes_at(layer, e);
        if ((size_t) s >= peer_slot_bytes_.size() || peer_slot_bytes_[(size_t) s] != sz) continue;
        if (free_place(layer, sz) < 0) continue;
        uint64_t on_main = ~0ull;
        const int32_t ms = oldest_slot(layer, /*homes_too=*/true, on_main, sz);
        if (ms < 0 || on_main == tick_) continue;
        const int32_t mo = owner_[(size_t) ms];
        const int lv_m = mo >= 0 ? (int) looks_[base + mo] : 0;
        const int gain = lv_e - lv_m;
        if (gain >= min_margin && gain > best_gain) {
            best_gain = gain;
            best_e = e;
            best_slot = (int32_t) s;
        }
    }
    if (best_e < 0) return;
    const uint64_t out_bytes = blob_bytes_at(layer, best_e);
    // Pick the warmest eligible RAM expert of the exact same byte size (not used this tick, not on main, not in flight)
    // to take the peer slot while `best_e` stages through RAM into the faster main card on its very next lookup.
    int rep_e = -1;
    uint16_t rep_looks = 0;
    uint64_t rep_stamp = 0;
    for (int r = 0; r < n_expert_; ++r) {
        if (!pinned(layer, r) || res_[base + r] >= 0 || stamp_[base + r] == tick_ || ram_in_flight(layer, r)) continue;
        const uint64_t r_bytes = blob_bytes_at(layer, r);
        if (exact_peer && r_bytes != out_bytes) continue;
        const uint16_t rl = looks_[base + r];
        const uint64_t rs = stamp_[base + r];
        if (rep_e < 0 || rl > rep_looks || (rl == rep_looks && rs > rep_stamp)) {
            rep_e = r;
            rep_looks = rl;
            rep_stamp = rs;
        }
    }
    if (rep_e < 0) return;
    const uint64_t in_bytes = blob_bytes_at(layer, rep_e);
    if (exact_peer && (in_bytes != out_bytes || out_bytes != peer_slot_bytes_[(size_t) best_slot])) return;
    const int32_t place = take_home_place(layer, rep_e, out_bytes);
    if (place < 0) return;
    const int rank = (int) (best_slot - lo);
    const int32_t local = peer_local_of(layer, rank);
    PeerMove mv{layer, rep_e, best_e, local, place, place_ptr(layer, place), ram_ptr(layer, rep_e), in_bytes, out_bytes};
    mv.card = peer_card_of(layer, rank);
    mv.upgrade_hint = true;
    peer_moves_.push_back(mv);
    peer_owner_[(size_t) best_slot] = rep_e;
    ema_peer_[(size_t) layer] = std::max(0.0f, ema_peer_[(size_t) layer] - 1.0f);
    ema_main_[(size_t) layer] += 1.0f;
    ++promoted_;
    ++upgraded_peer_;
}

}  // namespace basalt::core
