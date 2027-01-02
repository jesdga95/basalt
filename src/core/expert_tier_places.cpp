// src/core/expert_tier_places.cpp - the places of a layer's RAM experts: where each one is, and the free ones that the homes
// leaving a card go to.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/ram_classes.hpp"
#include "basalt/core/ram_pool.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::core {

// A place with slack holds each expert at the page offset it has in the file. That shift follows from the two offsets, so
// a place that changes experts has no state to update, and reads, copies and lookups all find an expert at one address.
uint8_t* ExpertTier::place_ptr(int layer, int place, int e) const {
    const uint64_t slack = core::policy::place_slack(homes_);
    int span = layer;
    if (ram_pool_.on()) {
        span = ram_pool_.at(place).span;
        place = ram_pool_.at(place).index;
    }
    uint64_t off = has_place_off(span) ? place_off_[(size_t) span][(size_t) place]
                                       : (uint64_t) place * (s_.layers[(size_t) span].blob_bytes + slack);
    if (slack > 0 && e >= 0) off += core::policy::place_shift(blob_off_at(layer, e), off);
    return ram_[(size_t) span] + (size_t) off;
}

uint64_t ExpertTier::place_cap(int layer, int place) const {
    if (ram_pool_.on()) return ram_pool_.at(place).cap;
    if (!has_place_off(layer)) return s_.layers[(size_t) layer].blob_bytes;
    const std::vector<uint64_t>& off = place_off_[(size_t) layer];
    return off[(size_t) place + 1] - off[(size_t) place] - core::policy::place_slack(homes_);
}

const uint8_t* ExpertTier::host_blob(int layer, int e) const {
    if (pinned(layer, e) || homes_.file > 0) return blob_of(layer, e);
    return nullptr;
}

const uint8_t* ExpertTier::pinned_blob(int layer, int e) const {
    return pinned(layer, e) && cuda_pinned(layer) ? blob_of(layer, e) : nullptr;
}

const uint8_t* ExpertTier::ram_blob(int layer, int e) const {
    return pinned(layer, e) ? blob_of(layer, e) : nullptr;
}

uint64_t ExpertTier::held_bytes(int layer) const {
    const uint64_t slack = core::policy::place_slack(homes_);
    if (!has_place_off(layer)) return (s_.layers[(size_t) layer].blob_bytes + slack) * (uint64_t) cover_;
    const bool exact = exact_places(layer);
    uint64_t n = 0;
    for (int e = 0; e < n_expert_; ++e)
        if (pinned(layer, e))
            n += exact ? blob_bytes_at(layer, e) : place_cap(layer, ram_idx_[(size_t) layer * n_expert_ + e]) + slack;
    return n;
}

uint64_t ExpertTier::ram_span(int layer) const {
    if (has_place_off(layer)) return place_off_[(size_t) layer].back();
    return (s_.layers[(size_t) layer].blob_bytes + core::policy::place_slack(homes_)) *
           (uint64_t) (cover_ + (ram_moves() ? 1 : 0));
}

int32_t ExpertTier::free_place(int layer, uint64_t bytes) const {
    const std::vector<int32_t>& free = free_places_[(size_t) layer];
    if (tiered_ram(layer)) {
        const size_t i = core::policy::pick_tightest_place(free, bytes, [&](int32_t p) { return place_cap(layer, p); });
        return i < free.size() ? free[i] : -1;
    }
    for (const int32_t p : free)
        if (!exact_places(layer) || place_cap(layer, p) == bytes) return p;
    return -1;
}

int32_t ExpertTier::take_place(int layer, uint64_t bytes) {
    const int32_t p = free_place(layer, bytes);
    std::erase(free_places_[(size_t) layer], p);
    return p;
}

void ExpertTier::open_ram_pool() {
    if (!s_.pool_ram || frozen() || homes_.file == 0 || cover_ <= 0 || !reads_.is_open() || direct_vram_ssd_ ||
        visit_reads_ || shared_held_ || looks_.empty())
        return;
    std::vector<core::policy::RamPool::Place> places;
    std::vector<int32_t> first((size_t) n_layers_);   // [layer] the number of its span's first place
    for (int l = 0; l < n_layers_; ++l) {
        first[(size_t) l] = (int32_t) places.size();
        const int n = has_place_off(l) ? (int) place_off_[(size_t) l].size() - 1 : cover_ + (ram_moves() ? 1 : 0);
        for (int i = 0; i < n; ++i) places.push_back({l, i, place_cap(l, i), cuda_pinned(l)});
    }
    basalt::log::info(s_.area.c_str(), "RAM expert tier: %d layers share %zu places", n_layers_, places.size());
    ram_pool_.open(n_layers_, n_expert_, std::move(places));
    for (int l = 0; l < n_layers_; ++l) {
        for (int e = 0; e < n_expert_; ++e)
            if (pinned(l, e)) set_ram(l, e, first[(size_t) l] + ram_idx_[(size_t) l * n_expert_ + e]);
        for (int32_t& p : free_places_[(size_t) l]) p += first[(size_t) l];
    }
    ram_pool_.set_floors(s_.top_k);
}

void ExpertTier::set_ram(int layer, int e, int32_t place) {
    ram_idx_[(size_t) layer * n_expert_ + e] = place;
    if (ram_pool_.on()) ram_pool_.own(place, layer, e);
}

int32_t ExpertTier::drop_ram(int layer, int e) {
    const int32_t place = std::exchange(ram_idx_[(size_t) layer * n_expert_ + e], -1);
    if (ram_pool_.on() && place >= 0) ram_pool_.vacate(place);
    return place;
}

int32_t ExpertTier::take_pool_place(int layer, uint64_t need) {
    const int32_t place = ram_pool_.victim(layer, need, cuda_pinned(layer), stamp_.data(), looks_.data(), tick_,
                                           core::policy::recent_look_span(n_layers_));
    if (place < 0) return -1;
    const int32_t out = ram_pool_.owner(place);
    return drop_ram(out / n_expert_, out % n_expert_);
}

int32_t ExpertTier::hold_ram(int layer, int e) {
    if (!ram_pool_.on()) return -1;
    const int32_t place = ram_idx_[(size_t) layer * n_expert_ + e];
    ram_pool_.hold(place);
    return place;
}

void ExpertTier::hold_upload(int layer, int e, const core::PeerExperts* peer, cudaEvent_t done) {
    if (const int32_t place = hold_ram(layer, e); place >= 0) uploads_.push_back({place, peer, done});
}

void ExpertTier::release_uploads() {
    std::erase_if(uploads_, [&](const Upload& u) {
        if (u.peer ? u.peer->fetch_busy() : cudaEventQuery(u.done) != cudaSuccess) return false;
        ram_pool_.release(u.place);
        return true;
    });
}

void ExpertTier::init_shared_ram_classes() {
    ram_class_caps_.clear();
    std::vector<std::pair<uint64_t, uint64_t>> sizes;
    for (int l = 0; l < n_layers_; ++l) {
        const uint64_t blob = s_.layers[(size_t) l].blob_bytes;
        if (!has_per_expert(l) || blob == 0) continue;
        sizes.push_back({blob, 0});
        for (int e = 0; e < n_expert_; ++e) sizes.push_back({blob_bytes_at(l, e), 1});
    }
    const std::vector<uint64_t> caps = core::policy::least_waste_classes(std::move(sizes), core::policy::kSpillRamClasses);
    if (caps.size() < 2) return;
    ram_class_caps_.assign((size_t) n_layers_, {});
    for (int l = 0; l < n_layers_; ++l) {
        const uint64_t blob = s_.layers[(size_t) l].blob_bytes;
        if (!has_per_expert(l) || blob == 0) continue;
        ram_class_caps_[(size_t) l].assign(caps.begin(), std::lower_bound(caps.begin(), caps.end(), blob) + 1);
    }
}

void ExpertTier::init_ram_classes() {
    if (s_.pool_ram && !frozen()) {
        init_shared_ram_classes();
        return;
    }
    ram_class_caps_.assign((size_t) n_layers_, {});
    bool any = false;
    for (int l = 0; l < n_layers_; ++l) {
        const uint64_t blob = s_.layers[(size_t) l].blob_bytes;
        if (!has_per_expert(l) || blob == 0) continue;
        std::vector<std::pair<uint64_t, uint64_t>> sizes{{blob, 0}};   // the widest class takes any expert
        for (int e = 0; e < n_expert_; ++e) sizes.push_back({blob_bytes_at(l, e), 1});
        std::vector<uint64_t> caps = core::policy::least_waste_classes(std::move(sizes), core::policy::kSpillRamClasses);
        if (caps.size() < 2) continue;
        ram_class_caps_[(size_t) l] = std::move(caps);
        any = true;
    }
    if (!any) ram_class_caps_.clear();
}

uint64_t ExpertTier::tiered_ram_bytes_for(const core::policy::Homes& h, const std::vector<int64_t>& base_counts) const {
    if (h.ram <= 0) return 0;
    const bool want_spare = h.file > 0 || h.main > 0 || h.peer > 0;
    const uint64_t spare = want_spare ? 1 : 0, slack = core::policy::place_slack(h);
    uint64_t sum = 0;
    std::vector<uint64_t> all, off_gpu, held;
    for (int l = 0; l < n_layers_; ++l) {
        if ((size_t) l >= ram_class_caps_.size() || ram_class_caps_[(size_t) l].empty()) {
            sum += (s_.layers[(size_t) l].blob_bytes + slack) * ((uint64_t) h.ram + spare);
            continue;
        }
        const int copies = h.main > 0 || (size_t) l >= base_counts.size() ? 0 : (int) base_counts[(size_t) l];
        all.clear();
        off_gpu.clear();
        held.clear();
        for (int r = 0; r < n_expert_; ++r) {
            const uint64_t b = blob_bytes_at(l, ranked(l, r));
            const core::policy::Place at = core::policy::place_of_rank(h, copies, r);
            all.push_back(b);
            if (at == core::policy::Place::Ram || at == core::policy::Place::File) off_gpu.push_back(b);
            if (at == core::policy::Place::Ram) held.push_back(b);
        }
        sum += core::policy::tiered_class_span_bytes(ram_class_caps_[(size_t) l], all, off_gpu, held, want_spare);
        if (!held.empty()) sum += slack * ((uint64_t) held.size() + spare);
    }
    return sum;
}

uint64_t ExpertTier::tiered_ram_bytes(int dev_homes, int ram_slots) const {
    return tiered_ram_bytes_for({dev_homes, 0, ram_slots, std::max(0, n_expert_ - dev_homes - ram_slots)}, {});
}

int ExpertTier::tiered_ram_places(uint64_t room, int dev_homes) const {
    int lo = 0, hi = std::max(0, n_expert_ - dev_homes - 1);
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (tiered_ram_bytes(dev_homes, mid) <= room) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

bool ExpertTier::ram_in_flight(int layer, int e) const {
    for (const Pending& p : pending_)
        if (p.layer == layer && p.expert == e) return true;
    for (const Queued& q : queue_)
        if (q.p.layer == layer && q.p.expert == e) return true;
    for (const PeerMove& m : peer_moves_)
        if (m.layer == layer && m.in == e) return true;
    return false;
}

bool ExpertTier::ram_evictable(int layer, int v) const {
    const size_t idx = (size_t) layer * n_expert_ + (size_t) v;
    return ram_idx_[idx] >= 0 && stamp_[idx] != tick_ && !(visit_reads_ && visited_[idx] == visits_) && !ram_in_flight(layer, v);
}

uint64_t ExpertTier::max_home_place_cap(int layer) const {
    if (!tiered_ram(layer)) return 0;
    uint64_t best = 0;
    for (const int32_t p : free_places_[(size_t) layer]) best = std::max(best, place_cap(layer, p));
    if ((size_t) layer < vacant_ram_.size())
        for (const int32_t p : vacant_ram_[(size_t) layer]) best = std::max(best, place_cap(layer, p));
    if (ram_pool_.on()) return std::max(best, ram_pool_.widest(layer, cuda_pinned(layer)));
    const uint64_t widest = ram_class_caps_[(size_t) layer].back();
    for (int v = 0; v < n_expert_ && best < widest; ++v) {
        const int32_t p = ram_idx_[(size_t) layer * n_expert_ + v];
        if (p >= 0 && place_cap(layer, p) > best && ram_evictable(layer, v)) best = place_cap(layer, p);
    }
    return best;
}

int32_t ExpertTier::take_home_place(int layer, int incoming_e, uint64_t need_bytes) {
    if (!tiered_ram(layer)) return take_place(layer, need_bytes);
    const auto cap_of = [&](int32_t p) { return place_cap(layer, p); };
    const auto take = [&](std::vector<int32_t>& places) -> int32_t {
        const size_t i = core::policy::pick_tightest_place(places, need_bytes, cap_of);
        if (i == places.size()) return -1;
        const int32_t p = places[i];
        places.erase(places.begin() + (ptrdiff_t) i);
        return p;
    };
    if (const int32_t p = take(free_places_[(size_t) layer]); p >= 0) return p;
    if ((size_t) layer < vacant_ram_.size())
        if (const int32_t p = take(vacant_ram_[(size_t) layer]); p >= 0) return p;
    // The file still holds the victim. Protect the incoming copy and any other active readers.
    if (ram_pool_.on()) {
        const int32_t source = hold_ram(layer, incoming_e);
        const int32_t place = take_pool_place(layer, need_bytes);
        ram_pool_.release(source);
        return place;
    }
    const size_t base = (size_t) layer * n_expert_;
    const std::vector<uint64_t>& used = visit_reads_ ? visited_ : stamp_;
    const auto evictable = [&](int v) { return v != incoming_e && ram_evictable(layer, v); };
    const int best = core::policy::pick_fitting_victim_by_use(
        &ram_idx_[base], &used[base], ram_looks(base), n_expert_, tick_, core::policy::recent_look_span(n_layers_),
        need_bytes, cap_of, evictable);
    return best < 0 ? -1 : drop_ram(layer, best);
}

std::vector<uint64_t> ExpertTier::swap_sizes(int layer) const {
    const bool inc_peer = peer_compact_ && homes_.peer > 0 && !lead_on_;
    const int copies = homes_.main > 0 ? 0 : (int) base_n(layer);
    return core::policy::swap_sizes_of_ranks(
        homes_, n_expert_, [&](int r) { return blob_bytes_at(layer, ranked(layer, r)); }, copies, inc_peer);
}

uint64_t ExpertTier::plan_home_swaps(bool any_per_expert, uint64_t base_ram_bytes, uint64_t swap_ram_room) {
    home_swaps_ = false;
    const bool peer_swap = homes_.peer > 0 && peer_compact_;
    const bool may_swap =
        any_per_expert && homes_.ram > 0 && homes_.file == 0 && (homes_.main > 0 || peer_swap) &&
        !lead_on_ && !split_stage() && !s_.diag_tier_frozen;
    if (!may_swap) return base_ram_bytes;
    uint64_t swap_ram_bytes = base_ram_bytes;
    for (int l = 0; l < n_layers_; ++l)
        if (has_per_expert(l))
            for (const uint64_t b : swap_sizes(l)) swap_ram_bytes += b;
    home_swaps_ = swap_ram_bytes > base_ram_bytes && swap_ram_bytes <= swap_ram_room;
    if (home_swaps_)
        basalt::log::info(s_.area.c_str(), "%s follow use",
                          homes_.main > 0 && peer_swap ? "the main and second card's homes"
                          : homes_.main > 0            ? "the main card's homes"
                                                       : "the second card's homes");
    else if (swap_ram_bytes == base_ram_bytes)
        basalt::log::warn(s_.area.c_str(),
                          "the GPU homes in layers with per-expert sizes stay fixed, which slows decode: "
                          "none has the size of an expert in RAM");
    else
        basalt::log::warn(s_.area.c_str(),
                          "the GPU homes in layers with per-expert sizes stay fixed, which slows decode: "
                          "to follow use they need %.1f GiB of RAM for the other experts, %llu MiB more than there is",
                          (double) swap_ram_bytes / 1073741824.0,
                          (unsigned long long) ((swap_ram_bytes - swap_ram_room + 1048575) / 1048576));
    return home_swaps_ ? swap_ram_bytes : base_ram_bytes;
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

}  // namespace basalt::core
