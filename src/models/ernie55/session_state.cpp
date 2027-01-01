// src/models/ernie55/session_state.cpp - ERNIE-5.5-Flash session: running state, cached cells, the KV floor and ceiling, position growth and trims, expert counts and memory limits.
#include "models/ernie55/session_internal.hpp"
#include "basalt/core/cell_copy.hpp"
#include "basalt/core/checkpoint_transfer.hpp"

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
    if (pos < 0 || pos > cells_valid_) return {model::Status::Error, "ernie55: checkpoint exceeds valid cells"};
    cells_valid_ = pos;
    feat_n_ = 0;
    draft_pending_ = false;
    last_draft_ = {};
    last_window_n_ = 0;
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

bool ErnieSession::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    const auto* src = dynamic_cast<const ErnieSession*>(&from);
    if (!src || src == this || &src->m_ != &m_ || positions < 0 || positions > m_.context() ||
        positions > src->cells_valid_ || positions > src->backed_ || nc_ != src->nc_ ||
        split_ != src->split_ || cut_ != src->cut_ || hca_.size() != src->hca_.size() ||
        dsa_.size() != src->dsa_.size()) return false;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.is_dsa(l)) {
            const auto& a = dsa_[(size_t) l];
            const auto& b = src->dsa_[(size_t) l];
            if (!a.kv_cache || !a.idx_k_cache || !b.kv_cache || !b.idx_k_cache) return false;
        } else {
            const auto& a = hca_[(size_t) l];
            const auto& b = src->hca_[(size_t) l];
            const size_t bytes = (size_t) (positions / std::max(1, g_.compress_ratios[(size_t) l]) + 1) * hca_row_bytes();
            if (!a.comp_cache || !b.comp_cache || bytes > a.comp_bytes || bytes > b.comp_bytes) return false;
        }
    }
    return true;
}

model::Result ErnieSession::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions))
        return {model::Status::Refused, "ernie55: incompatible positional cache copy"};
    auto& src = static_cast<ErnieSession&>(from);
    const auto stream = [](const ErnieSession& s, int c) {
        return !s.split_ || s.card_ == c ? s.stream_ : s.cs_[(size_t) c].stream;
    };
    core::CellCopyPlan plan;
    for (int c = 0; c < nc_; ++c) {
        const int dev = m_.card_device(c);
        for (ErnieSession* owner : {this, &src}) {
            const bool live = !owner->split_ || owner->card_ == c;
            const auto& card = owner->cs_[(size_t) c];
            plan.add_stream(dev, stream(*owner, c));
            plan.add_stream(dev, live ? owner->copy_stream_ : card.copy_stream);
            plan.add_stream(dev, live ? owner->ra_stream_ : card.ra_stream);
            plan.add_stream(dev, live ? owner->ring_stream_ : card.ring_stream);
        }
    }
    for (int l = 0; l < g_.n_layers; ++l) {
        const int c = m_.card_of(l), dev = m_.card_device(c);
        const auto rows = [&](void* to, const void* from_cells, size_t bytes, int64_t n) {
            plan.rows(to, from_cells, bytes, n, 0, 0, dev, stream(*this, c), stream(src, c));
        };
        if (g_.is_dsa(l)) {
            rows(dsa_[(size_t) l].kv_cache, src.dsa_[(size_t) l].kv_cache, dsa_row_bytes(), positions);
            rows(dsa_[(size_t) l].idx_k_cache, src.dsa_[(size_t) l].idx_k_cache, idx_row_bytes(), positions);
        } else {
            rows(hca_[(size_t) l].comp_cache, src.hca_[(size_t) l].comp_cache, hca_row_bytes(),
                 positions / std::max(1, g_.compress_ratios[(size_t) l]) + 1);
        }
    }
    std::string err;
    if (!plan.valid(err) || !src.join_moe(err) || !join_moe(err) || !plan.drain(err))
        return {model::Status::Error, err};
    if (!ensure_positions(positions, err))
        return {grow_failed_ ? model::Status::Refused : model::Status::Error, "ernie55: " + err};
    cells_valid_ = 0;
    if (!plan.copy(err)) return {model::Status::Error, err};
    cells_valid_ = positions;
    feat_n_ = 0;
    draft_pending_ = false;
    last_draft_ = {};
    last_window_n_ = 0;
    if (drafter_) drafter_->reset(dwin_);
    return {};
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
            basalt::core::map_copy_target(p, n);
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
        cells_valid_ = 0;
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
    cells_valid_ = 0;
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
    cells_valid_ = positions;
    return {};
}

// --kv-pool full|N: each card holds the floor's pages of its DSA caches (kv_floor_shape) before any session maps them, so
// growth inside the floor takes them and a trim never gives them back to the driver. The floor is the model's, held once
// per card by its first session, out of what the card has beyond the expert tier's least placement (opened next), so the
// count a refusal names leaves the tier room to open.
bool ErnieSession::hold_kv_floor(std::string& err) {
    if (m_.flags().kv_floor == 0) return true;
    for (int c = 0; c < nc_; ++c) {
        ToCard here{*this, c};
        if (m_.kv_hold(c).reservoir.floor_pages() > 0) continue;
        if (!core::hold_kv_floor(m_.kv_hold(c), m_.flags().kv_floor, kv_floor_shape(m_, c), UINT64_MAX, err)) return false;
    }
    return true;
}

core::KvFloorShape ErnieSession::kv_floor_shape(ErnieModel& m, int card) {
    const Geometry& g = m.pack().geo;
    ErnieSession probe(m);
    probe.stride_ = m.expert_stride();
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    const uint64_t dsa_row = probe.dsa_row_bytes(), idx_row = probe.idx_row_bytes();
    int dsa = 0;   // the card's MLA-DSA layers: a latent cache and an indexer cache each, over the whole context
    for (int l = 0; l < g.n_layers; ++l) dsa += g.is_dsa(l) && m.card_of(l) == card;
    const int64_t ctx = m.context();
    core::KvFloorShape s;
    s.label = m.cards() > 1 ? "CUDA" + std::to_string(m.card_device(card)) : std::string();
    s.plan.slots = m.sessions();
    s.plan.context = ctx;
    s.plan.conv = [=](int64_t p) {
        const uint64_t q = (uint64_t) std::min(p, ctx);
        return (uint64_t) dsa * (core::kv_pages(q * dsa_row, gran) + core::kv_pages(q * idx_row, gran));
    };
    s.after = core::ExpertTier::least_free(m.tier_spec(card), probe.tier_reserve());
    return s;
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
    const int dev = m_.card_device(c);
    uint64_t tier_bytes = 0;
    bool found = false;
    const auto cs = tier->slots_by_card();
    for (const core::ExpertTier::CardSlots& s : cs) {
        if (s.device == dev) {
            tier_bytes = s.bytes;
            found = true;
            break;
        }
    }
    if (!found) tier_bytes = !cs.empty() ? cs.front().bytes : (uint64_t) tier->slots() * (uint64_t) stride_;
    return (double) free_on_device(dev) - (double) tier->free_floor() +
           (double) tier_bytes - (double) prompt_floor_bytes();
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
        bool no_room = false;
        for (int l = 0; ok && l < g_.n_layers; ++l) {
            if (!g_.is_dsa(l)) continue;
            const int c = m_.card_of(l);
            ToCard lc{*this, c};
            const core::ExpertTier* tier = m_.shared_tier(c).tier.get();
            const uint64_t keep = tier ? tier->free_floor() : (256ull << 20);
            auto& s = dsa_[(size_t) l];
            core::KvReservoir* pages = &m_.kv_hold(c).reservoir;
            ok = s.kv_ea->ensure((uint64_t) target * dsa_r, keep, e, nullptr, pages);
            no_room = !ok && s.kv_ea->out_of_memory();
            if (ok) {
                ok = s.idx_ea->ensure((uint64_t) target * idx_r, keep, e, nullptr, pages);
                no_room = !ok && s.idx_ea->out_of_memory();
            }
            if (!ok) {
                if (!s.kv_ea->usable() || !s.idx_ea->usable()) {
                    reclaim_lent();
                    err = "elastic KV mapping failed: " + e;
                    return false;
                }
            }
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
            grow_failed_ = no_room;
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
    cells_valid_ = std::min(cells_valid_, target);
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
ErnieSession::ExpertCounts ErnieSession::expert_counts() const { return core::tier_counts(tiers()); }

std::vector<ErnieSession::CardExperts> ErnieSession::experts_by_card() const { return core::tier_cards(tiers()); }

// each layer's KV on the card that runs it: the HCA caches and compressor state whole, the DSA caches as backed
std::vector<ErnieSession::CardKv> ErnieSession::kv_by_card() const {
    std::vector<CardKv> out;
    for (int c = 0; c < nc_; ++c) out.push_back({m_.card_device(c), 0});
    for (int l = 0; l < g_.n_layers; ++l) {
        uint64_t& n = out[(size_t) std::min(m_.card_of(l), nc_ - 1)].bytes;
        if (!g_.is_dsa(l)) {
            const auto& s = hca_[(size_t) l];
            n += s.win_bytes + s.comp_bytes + 2 * s.state_bytes;
            continue;
        }
        const auto& s = dsa_[(size_t) l];
        if (s.kv_ea) n += s.kv_ea->backed();
        if (s.idx_ea) n += s.idx_ea->backed();
    }
    return out;
}

std::vector<ErnieSession::CardKv> ErnieSession::kv_unmapped_by_card() const {
    std::vector<CardKv> out;
    for (int c = 0; c < m_.cards(); ++c)
        if (const uint64_t held = m_.kv_hold(c).reservoir.free_bytes(); held > 0) out.push_back({m_.card_device(c), held});
    return out;
}

// The two cards' tiers cover the MoE layers in one contiguous range each, so their maps join in order.
bool ErnieSession::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    return core::tier_map(tiers(), total, homes, routed);
}

std::string ErnieSession::info_words() const {
    const std::string kv = m_.cache_fp8() ? "kv=fp8" : "kv=fp16";
    const std::string words = core::tier_info_words(tiers(), kv);
    return words.empty() ? kv + " " + program::spill_words({}) : words;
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
