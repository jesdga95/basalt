// src/models/ernie55/session_state.cpp - ERNIE-5.5-Flash session: running state, cached cells, the KV floor and ceiling, position growth and trims, expert counts and memory limits.
#include "models/ernie55/session_internal.hpp"

namespace basalt::models::ernie55 {

size_t ErnieSession::running_bytes() const {
    size_t tot = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (!g_.is_dsa(l)) {
            const auto& s = hca_[(size_t) l];
            tot += s.win_bytes + 2 * s.state_bytes;
        }
    }
    return tot;
}

model::Result ErnieSession::running_state(int64_t, bool, core::RunningState& rs) {
    const EndCall end_call{*this};
    set_card(0);   // the first part's card stands in the members: its stream copies rs.regions out
    rs.stream = stream_;
    rs.regions.clear();
    rs.peer_regions.clear();
    rs.head.clear();
    rs.peer_stream = nullptr;
    rs.peer_device = -1;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.is_dsa(l)) continue;
        const auto& s = hca_[(size_t) l];
        auto& into = m_.card_of(l) == 0 ? rs.regions : rs.peer_regions;
        into.push_back({s.win_cache, s.win_bytes});
        into.push_back({s.state_kv, s.state_bytes});
        into.push_back({s.state_score, s.state_bytes});
    }
    if (split_ && !rs.peer_regions.empty()) {   // the other card's caches are read on that card itself
        rs.peer_stream = cs_[(size_t) 1].stream;
        rs.peer_device = m_.card_device(1);
    }
    return {};
}

model::Result ErnieSession::running_restored(int64_t pos, const uint8_t*) {
    if (drafter_) drafter_->forget_from(dwin_, pos);
    return {};
}

int ErnieSession::hca_ratio() const {
    for (int l = 0; l < g_.n_layers; ++l)
        if (!g_.is_dsa(l)) return std::max(1, g_.compress_ratios[(size_t) l]);
    return 1;
}

size_t ErnieSession::cells_bytes(int64_t positions) const {
    if (positions <= 0) return 0;
    size_t tot = 0;
    const size_t hca_r = hca_row_bytes(), dsa_r = dsa_row_bytes(), idx_r = idx_row_bytes();
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.is_dsa(l)) {
            tot += (size_t) positions * (dsa_r + idx_r);
        } else {
            const int ratio = std::max(1, g_.compress_ratios[(size_t) l]);
            tot += (size_t) (positions / ratio + 1) * hca_r;
        }
    }
    return tot;
}

model::Result ErnieSession::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context())
        return {model::Status::Error, "ernie55: positions past context"};
    EndCall end_call{*this};
    set_card(0);
    std::string err;
    if (!ck(cudaStreamSynchronize(stream_), "save_cells sync", err)) return {model::Status::Error, err};
    if (split_) {
        const ToCard there{*this, 1};
        if (!ck(cudaStreamSynchronize(stream_), "save_cells peer sync", err)) return {model::Status::Error, err};
    }
    kv.clear();
    if (positions == 0) return {};
    kv.reserve((size_t) g_.n_layers);
    const size_t hca_r = hca_row_bytes(), dsa_r = dsa_row_bytes(), idx_r = idx_row_bytes();
    const auto down = [](const uint8_t* dev, core::ConversationBuffer& to) {
        return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
            return basalt::core::device_copy(p, dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        });
    };
    for (int l = 0; l < g_.n_layers; ++l) {
        const core::OnDevice here(m_.card_device(m_.card_of(l)));   // the layer's caches stand on its own card
        core::ConversationKv k;
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = 1;
        if (g_.is_dsa(l)) {
            const auto& s = dsa_[(size_t) l];
            k.head_dim = g_.mla_kv_lora + g_.mla_qk_rope;
            k.idx_dim = g_.idx_dim;
            k.k.resize_for_overwrite((size_t) positions * dsa_r);
            k.v.resize_for_overwrite((size_t) positions * idx_r);
            if (!down(s.kv_cache, k.k) || !down(s.idx_k_cache, k.v))
                return {model::Status::Error, "ernie55: reading a DSA cache back failed"};
        } else {
            const auto& s = hca_[(size_t) l];
            const int ratio = std::max(1, g_.compress_ratios[(size_t) l]);
            const int64_t rows = positions / ratio + 1;
            k.head_dim = g_.hca_head_dim;
            k.pooled_rows = rows;
            k.idx_dim = g_.hca_head_dim;
            k.pooled.resize_for_overwrite((size_t) rows * hca_r);
            if (!down(s.comp_cache, k.pooled))
                return {model::Status::Error, "ernie55: reading an HCA compressed cache back failed"};
        }
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result ErnieSession::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context())
        return {model::Status::Error, "ernie55: positions past context"};
    if (positions == 0) {
        if (drafter_) drafter_->reset(dwin_);
        draft_pending_ = false;
        return {};
    }
    if (kv.size() != (size_t) g_.n_layers)
        return {model::Status::Error, "ernie55: a parked conversation has a different layer count"};
    EndCall end_call{*this};
    set_card(0);
    std::string err;
    if (positions > backed_ && !ensure_positions(positions, err))
        return {grow_failed_ ? model::Status::Refused : model::Status::Error, "ernie55: " + err};
    if (!ck(cudaStreamSynchronize(stream_), "restore_cells sync", err)) return {model::Status::Error, err};
    if (split_) {
        const ToCard there{*this, 1};
        if (!ck(cudaStreamSynchronize(stream_), "restore_cells peer sync", err))
            return {model::Status::Error, err};
    }
    const size_t hca_r = hca_row_bytes(), dsa_r = dsa_row_bytes(), idx_r = idx_row_bytes();
    const auto up = [](uint8_t* dev, const core::ConversationBuffer& from) {
        return from.visit(0, from.size(), [&](const uint8_t* p, size_t n, size_t at) {
            return basalt::core::device_copy(dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
        });
    };
    for (int l = 0; l < g_.n_layers; ++l) {
        const core::OnDevice here(m_.card_device(m_.card_of(l)));   // the layer's caches stand on its own card
        const core::ConversationKv& k = kv[(size_t) l];
        if (k.format != cell_format() || k.page_size != 1 || k.cells != positions)
            return {model::Status::Error, "ernie55: a parked conversation has other caches"};
        if (g_.is_dsa(l)) {
            const auto& s = dsa_[(size_t) l];
            if (k.pooled_rows != 0 || k.k.size() != (size_t) positions * dsa_r ||
                k.v.size() != (size_t) positions * idx_r)
                return {model::Status::Error, "ernie55: a parked conversation has mismatched DSA caches"};
            if (!up(s.kv_cache, k.k) || !up(s.idx_k_cache, k.v))
                return {model::Status::Error, "ernie55: writing a DSA cache back failed"};
        } else {
            const auto& s = hca_[(size_t) l];
            const int ratio = std::max(1, g_.compress_ratios[(size_t) l]);
            const int64_t rows = positions / ratio + 1;
            if (k.pooled_rows != rows || k.pooled.size() != (size_t) rows * hca_r)
                return {model::Status::Error, "ernie55: a parked conversation has mismatched HCA caches"};
            if (!up(s.comp_cache, k.pooled))
                return {model::Status::Error, "ernie55: writing an HCA compressed cache back failed"};
        }
    }
    if (drafter_) drafter_->reset(dwin_);
    draft_pending_ = false;
    return {};
}

// --kv-pool full|N: each card holds the pages of its DSA caches' first kv_base() positions (the floor) before they are mapped,
// so growth above them takes new pages and a trim never gives the floor back to the driver
bool ErnieSession::hold_kv_floor(std::string& err) {
    if (m_.flags().kv_floor == 0) return true;
    const int64_t floor = std::min<int64_t>(m_.context(), m_.flags().kv_floor == core::kKvFloorFull ? m_.context() : m_.flags().kv_floor);
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    const auto up = [&](uint64_t b) { return gran ? (b + gran - 1) / gran * gran : b; };
    for (int c = 0; c < nc_; ++c) {
        const auto bytes_at = [&](int64_t p) {
            uint64_t n = 0;
            for (int l = 0; l < g_.n_layers; ++l)
                if (g_.is_dsa(l) && m_.card_of(l) == c) n += up((uint64_t) p * dsa_row_bytes()) + up((uint64_t) p * idx_row_bytes());
            return n;
        };
        ToCard here{*this, c};
        if (bytes_at(floor) == 0) continue;
        if (!core::hold_kv_floor(m_.kv_hold(c), m_.flags().kv_floor, {1, m_.context(), bytes_at}, UINT64_MAX,
                                 std::string("ernie55") + (nc_ > 1 ? " card " + std::to_string(c) : ""), err))
            return false;
    }
    return true;
}

size_t ErnieSession::free_on_device(int device) {
    int was = 0;
    cudaGetDevice(&was);
    cudaSetDevice(device);
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) free_b = 0;
    cudaSetDevice(was);
    return free_b;
}

double ErnieSession::card_dsa_cell_bytes(int c) const {
    int dsa = 0;
    for (int l = 0; l < g_.n_layers; ++l)
        if (g_.is_dsa(l) && m_.card_of(l) == c) ++dsa;
    return (double) dsa * (double) (dsa_row_bytes() + idx_row_bytes());
}

double ErnieSession::card_spare_bytes(int c) const {
    const core::ExpertTier* tier = m_.shared_tier(c).tier.get();
    if (!tier) return 0.0;
    return (double) free_on_device(m_.card_device(c)) - (double) tier->free_floor() +
           (double) tier->slots() * (double) stride_ - (double) prompt_floor_bytes();
}

int64_t ErnieSession::kv_ceiling() {
    if (!elastic()) return -1;
    double spare[2] = {}, cells[2] = {};
    for (int c = 0; c < nc_; ++c) {
        if (!m_.shared_tier(c).tier) return -1;
        spare[(size_t) c] = card_spare_bytes(c);
        cells[(size_t) c] = card_dsa_cell_bytes(c);
    }
    return ctxp::split_ceiling(backed_, m_.context(), nc_, spare, cells);
}

int64_t ErnieSession::kv_ceiling_total() const {
    if (!elastic()) return -1;
    double spare[2] = {}, cells[2] = {};
    for (int c = 0; c < nc_; ++c) {
        if (!m_.shared_tier(c).tier) return -1;
        spare[(size_t) c] = card_spare_bytes(c);
        cells[(size_t) c] = card_dsa_cell_bytes(c);
    }
    return ctxp::split_ceiling(backed_ * m_.sessions(), (int64_t) m_.sessions() * m_.context(), nc_, spare, cells);
}

uint64_t ErnieSession::grow_bytes_card(int c, int64_t target) const {
    uint64_t total = 0;
    const size_t dsa_r = dsa_row_bytes(), idx_r = idx_row_bytes();
    for (int l = 0; l < g_.n_layers; ++l) {
        if (!g_.is_dsa(l) || m_.card_of(l) != c) continue;
        const auto& s = dsa_[(size_t) l];
        if (s.kv_ea) total += s.kv_ea->growth((uint64_t) target * dsa_r);
        if (s.idx_ea) total += s.idx_ea->growth((uint64_t) target * idx_r);
    }
    return total;
}

bool ErnieSession::ensure_positions(int64_t positions, std::string& err) {
    grow_failed_ = false;
    if (positions <= backed_) return true;
    const int64_t target = !elastic() ? m_.context()
        : positions <= kv_base() ? kv_base()
        : std::min<int64_t>(m_.context(), (positions + kGrowPositions - 1) / kGrowPositions * kGrowPositions);
    const size_t dsa_r = dsa_row_bytes(), idx_r = idx_row_bytes();
    bool any_tier = false;
    for (int c = 0; c < nc_; ++c) any_tier = any_tier || (m_.shared_tier(c).tier != nullptr);
    bool lent[2] = {false, false};
    bool lent_all = false;
    auto reclaim_lent = [&]() {
        if (prompt_rows_ > 0) return;
        for (int c = 0; c < nc_; ++c) {
            if (!lent[(size_t) c]) continue;
            core::ExpertTier* tier = m_.shared_tier(c).tier.get();
            if (!tier) continue;
            ToCard tc{*this, c};
            std::string r;
            if (!tier->reclaim(r))
                basalt::log::warn("basalt ernie55", "elastic KV grow: card %d tier reclaim: %s", c, r.c_str());
        }
    };
    for (int attempt = 0; attempt < 4; ++attempt) {
        std::string e;
        bool ok = true;
        for (int l = 0; ok && l < g_.n_layers; ++l) {
            if (!g_.is_dsa(l)) continue;
            const int c = m_.card_of(l);
            ToCard lc{*this, c};
            const core::ExpertTier* tier = m_.shared_tier(c).tier.get();
            const uint64_t keep = tier ? tier->free_floor() : (256ull << 20);
            auto& s = dsa_[(size_t) l];
            core::KvReservoir* pages = &m_.kv_hold(c).reservoir;
            ok = s.kv_ea->ensure((uint64_t) target * dsa_r, keep, e, nullptr, pages) &&
                 s.idx_ea->ensure((uint64_t) target * idx_r, keep, e, nullptr, pages);
        }
        if (ok) {
            backed_ = target;
            reclaim_lent();
            return true;
        }
        if (!any_tier || attempt == 3 || lent_all) {
            reclaim_lent();
            err = "elastic KV cannot grow to " + std::to_string(target) + " positions: " + e +
                  "; a smaller --max-context leaves more for the expert tier";
            grow_failed_ = true;
            return false;
        }
        for (int c = 0; c < nc_; ++c) {
            core::ExpertTier* tier = m_.shared_tier(c).tier.get();
            if (!tier) continue;
            const uint64_t need_c = grow_bytes_card(c, target);
            if (need_c == 0) continue;
            ToCard tc{*this, c};
            cudaStreamSynchronize(stream_);
            if (attempt == 0) {
                if (ring_) ring_close();
                tier->shrink();
            } else if (attempt == 1 && tier->partial_lend() && tier->lend(need_c)) {
                lent[(size_t) c] = true;
            } else {
                tier->lend_all();
                lent[(size_t) c] = true;
                lent_all = true;
            }
        }
    }
    return false;
}

int64_t ErnieSession::trim_kv(int64_t keep) {
    if (!elastic()) return 0;
    const int64_t target = keep <= kv_base() ? kv_base()
        : std::min<int64_t>(m_.context(), (keep + kGrowPositions - 1) / kGrowPositions * kGrowPositions);
    if (backed_ <= target) return 0;
    EndCall end_call{*this};
    for (int c = 0; c < nc_; ++c) {
        ToCard tc{*this, c};
        cudaStreamSynchronize(stream_);
    }
    const size_t dsa_r = dsa_row_bytes(), idx_r = idx_row_bytes();
    for (int l = 0; l < g_.n_layers; ++l) {
        if (!g_.is_dsa(l)) continue;
        ToCard lc{*this, m_.card_of(l)};
        auto& s = dsa_[(size_t) l];
        core::KvReservoir* pages = &m_.kv_hold(m_.card_of(l)).reservoir;
        if (s.kv_ea) s.kv_ea->trim((uint64_t) target * dsa_r, pages);
        if (s.idx_ea) s.idx_ea->trim((uint64_t) target * idx_r, pages);
    }
    const int64_t freed = backed_ - target;
    basalt::log::info("basalt ernie55", "elastic KV: %lld -> %lld positions backed", (long long) backed_,
                      (long long) target);
    backed_ = target;
    if (prompt_rows_ == 0) {
        for (int c = 0; c < nc_; ++c) {
            core::ExpertTier* tier = m_.shared_tier(c).tier.get();
            if (!tier) continue;
            ToCard tc{*this, c};
            std::string e;
            if (!tier->reclaim(e, /*restore_lent=*/true))
                basalt::log::warn("basalt ernie55", "elastic KV trim: card %d tier reclaim failed: %s", c, e.c_str());
            tier->grow();
        }
    }
    return freed;
}

// Every card of a split keeps its tier's counts of its own part of the layers: the totals answer for the run.
ErnieSession::ExpertCounts ErnieSession::expert_counts() const {
    ExpertCounts n;
    for (int c = 0; c < nc_; ++c) {
        const auto& t = m_.shared_tier(c).tier;
        if (!t) continue;
        n.hits += t->hits();
        n.lookups += t->lookups();
        n.offloaded += t->offloaded();
        n.files += t->file_lookups();
    }
    return n;
}

std::vector<ErnieSession::CardExperts> ErnieSession::experts_by_card() const {
    std::vector<CardExperts> out;
    for (int c = 0; c < nc_; ++c) {
        const auto& t = m_.shared_tier(c).tier;
        if (!t) continue;
        for (const auto& s : t->slots_by_card()) out.push_back({s.device, s.slots, s.bytes});
    }
    return out;
}

int64_t ErnieSession::kv_bytes() const {
    int64_t tot = kv_bytes_;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (!g_.is_dsa(l)) continue;
        const auto& s = dsa_[(size_t) l];
        if (s.kv_ea) tot += (int64_t) s.kv_ea->backed();
        if (s.idx_ea) tot += (int64_t) s.idx_ea->backed();
    }
    return tot;
}

// The two cards' tiers cover the MoE layers in one contiguous range each, so their maps join in order.
bool ErnieSession::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    bool any = false;
    std::vector<uint8_t> pair_home;
    std::vector<uint32_t> lookups;
    for (int c = 0; c < nc_; ++c) {
        const auto& t = m_.shared_tier(c).tier;
        if (!t) continue;
        std::vector<uint8_t> c_home;
        std::vector<uint32_t> c_look;
        t->expert_pairs(c_home, c_look);
        pair_home.insert(pair_home.end(), c_home.begin(), c_home.end());
        lookups.insert(lookups.end(), c_look.begin(), c_look.end());
        any = true;
    }
    total = (int64_t) pair_home.size();
    core::expert_map_build(pair_home, lookups, homes, routed);   // one map over the tiers' pairs in layer order
    return any;
}

std::string ErnieSession::info_words() const {
    const std::string kv = m_.cache_fp8() ? "kv=fp8" : "kv=fp16";
    int64_t slots = 0, primary = 0, ram_mib = 0;
    program::ExpertSpill spill{};
    bool any = false;
    for (int c = 0; c < nc_; ++c) {
        const auto& t = m_.shared_tier(c).tier;
        if (!t) continue;
        slots += (int64_t) t->gpu_slots();
        primary += (int64_t) t->slots();
        ram_mib += t->ram_bytes() >> 20;
        spill.experts += t->spill().experts;
        spill.total += t->spill().total;
        spill.bytes += t->spill().bytes;
        any = true;
    }
    return any ? "expert_slots=" + std::to_string(slots) + " expert_slots_primary=" + std::to_string(primary) +
                     " ram_experts_mib=" + std::to_string(ram_mib) + " " + kv + " " + program::spill_words(spill)
               : kv + " " + program::spill_words({});
}

model::Result ErnieSession::set_low_memory(bool low, int64_t& expert_slots) {
    std::string e;
    expert_slots = 0;
    for (int c = 0; c < nc_; ++c) {
        const auto& t = m_.shared_tier(c).tier;
        if (!t) return {model::Status::Error, "ernie55: the expert tier is not open"};
        const ToCard there{*this, c};
        if (const cudaError_t se = cudaStreamSynchronize(stream_); se != cudaSuccess)
            return {model::Status::Error, std::string("ernie55: cudaStreamSynchronize: ") + cudaGetErrorString(se)};
        if (low) {
            t->lend_all();
        } else {
            if (!t->reclaim(e, /*restore_lent=*/true)) return {model::Status::Error, "ernie55: " + e};
            t->grow();
        }
        expert_slots += (int64_t) t->gpu_slots();
    }
    return {};
}

model::Result ErnieSession::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    std::string e;
    expert_slots = 0;
    for (int c = 0; c < nc_; ++c) {
        const auto& t = m_.shared_tier(c).tier;
        if (!t) return {model::Status::Error, "ernie55: the expert tier is not open"};
        const ToCard there{*this, c};
        if (const cudaError_t se = cudaStreamSynchronize(stream_); se != cudaSuccess)
            return {model::Status::Error, std::string("ernie55: cudaStreamSynchronize: ") + cudaGetErrorString(se)};
        if (!t->replan(mib, e)) return {model::Status::Error, "ernie55: " + e};
        expert_slots += (int64_t) t->gpu_slots();
    }
    return {};
}

const DevTensor* ErnieSession::req_t(const std::string& name, std::string& err) const {
    const DevTensor* t = m_.tensor(name);
    if (!t) err = "ernie55: missing tensor " + name;
    return t;
}

}  // namespace basalt::models::ernie55
