// src/models/hy4flash/session_state.cpp - Session state: KV back, trim and pool, expert counts and map, info words, memory limits, running state and cell save and restore.
#include "models/hy4flash/session_internal.hpp"
#include "basalt/core/cell_copy.hpp"

namespace basalt::models::hy4flash {

// ---- the KV pool (model/adapter.hpp): each card's latent caches, pooled keys and slot state back from that card's pool
model::Result Session::kv_back(int64_t positions) {
    const core::OnDevice on(m_.device());
    if (positions > m_.context()) return {model::Status::Refused, "hy4flash: positions past the context"};
    std::string e;
    if (!ensure_positions(positions, e))
        return {grow_failed_ ? model::Status::Refused : model::Status::Error, "hy4flash: " + e, grow_host_pressure_};
    if (positions > 0 && !ensure_slot_active(e)) return {model::Status::Error, "hy4flash: " + e};
    return {};
}

bool Session::kv_backed(int64_t positions) const {
    if (positions > m_.context()) return false;
    if (positions > 0 && !active_state_) return false;
    if (positions <= backed_) return true;
    if (backed_ == 0 && m_.dfly()) return false;
    const int cards = split_ ? 2 : 1;
    for (int c = 0; c < cards; ++c)
        if (!pk_[(size_t) c].usable() || pk_[(size_t) c].growth(positions) > 0 || pk_[(size_t) c].host_growth(positions) > 0)
            return false;
    return true;
}

void Session::kv_trim(int64_t positions) {
    const core::OnDevice on(m_.device());
    if (positions >= backed_) return;
    if (positions <= 0) release_slot_state();
    cudaStreamSynchronize(stream_);
    if (split_) cudaStreamSynchronize(cs_[1].stream);   // both cards' caches hold rows up to backed_
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {
        ToCard tc(*this, c);
        pk_[(size_t) c].trim(std::max<int64_t>(positions, 0), m_.kv_pool(c));
    }
    backed_ = std::max<int64_t>(positions, 0);
    cells_valid_ = std::min(cells_valid_, backed_);
}

std::string Session::kv_pool_line() const {
    char line[240];
    const core::KvPool& p = m_.kv_pool(0).pool;
    const uint64_t dev = pk_[0].device_backing() + pk_[1].device_backing();
    const uint64_t all = pk_[0].backing() + pk_[1].backing();
    const uint64_t host = all > dev ? all - dev : 0;
    if (host > 0)
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB VRAM + %.0f MiB host VMM",
                      (double) p.free() / 1048576.0, (double) p.budget() / 1048576.0, (double) dev / 1048576.0, (double) host / 1048576.0);
    else
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                      (double) p.budget() / 1048576.0, (double) dev / 1048576.0);
    return line;
}

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (positions > m_.context()) return 0;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    const int cards = split_ ? 2 : 1;
    std::array<core::KvCardNeed, 2> need{};
    for (int c = 0; c < cards; ++c) {
        const core::SharedKvPool& shared = m_.kv_pool(c);
        const core::PooledKv& pk = pk_[(size_t) c];
        uint64_t grow = positions > backed_ ? pk.growth(positions) : 0;
        if (positions > backed_ && backed_ == 0 && m_.dfly() && c == m_.head_card() && pk.unmapped() == 0)
            grow += m_.drafter_bytes();
        const std::lock_guard<std::mutex> lk(shared.mu);
        need[(size_t) c] = {grow, shared.pool.free(), other->pk_[(size_t) c].pool_held()};
    }
    return core::kv_pool_fits_after(need.data(), (size_t) cards);
}

// Each card's expert tier wants the slots that caches closed back (core::ExpertTier::closed_wanted).
uint64_t Session::kv_room_wanted(int64_t) {
    const core::OnDevice on(m_.device());
    uint64_t want = 0;
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {
        core::ExpertTier* t = tier_of(c);
        if (!t) continue;
        int was = 0;
        cudaGetDevice(&was);
        cudaSetDevice(m_.card_device(c));
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) want += t->closed_wanted(free_b);
        cudaSetDevice(was);
    }
    return want;
}

// Caches gave room back (idle conversations left VRAM): the tiers' closed slots open again.
void Session::kv_room_take() {
    const core::OnDevice on(m_.device());
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {
        core::ExpertTier* t = tier_of(c);
        if (!t || t->closed_wanted(0) == 0) continue;
        ToCard tc(*this, c);
        cudaDeviceSynchronize();
        std::string e;
        if (!t->reclaim(e, /*restore=*/true)) basalt::log::warn("basalt hy4flash", "the expert tier stays small: %s", e.c_str());
        t->grow();
    }
}

Session::ExpertCounts Session::expert_counts() const { return core::tier_counts(tiers()); }

std::vector<Session::CardExperts> Session::experts_by_card() const { return core::tier_cards(tiers()); }

double Session::off_card_expert_share() const {
    const int64_t total = (int64_t) (g_.n_layers - g_.n_dense) * g_.n_expert;
    if (total <= 0 || !tier_of(0)) return 0.0;
    // Each split tier counts its own layers. A peer tier already includes the other card.
    int64_t resident = 0;
    for (const core::ExpertTier* t : tiers())
        if (t) resident += t->gpu_slots();
    return std::clamp((double) (total - resident) / (double) total, 0.0, 1.0);
}

// the conversation's memory as its pools back it now (VRAM only; host-VMM latent rows live in pinned RAM)
std::vector<Session::CardKv> Session::kv_by_card() const {
    std::vector<CardKv> out;
    for (int c = 0; c < m_.cards(); ++c) out.push_back({m_.card_device(c), pk_[(size_t) c].device_backing()});
    return out;
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    std::vector<CardKv> out;
    for (int c = 0; c < m_.cards(); ++c)
        if (const uint64_t held = m_.kv_pool(c).reservoir.free_bytes(); held > 0) out.push_back({m_.card_device(c), held});
    return out;
}

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    return core::tier_map(tiers(), total, homes, routed);
}

std::string Session::info_words() const {
    const std::string kv = std::string("kv=") + kv_row_name(m_.cache_format());   // what a community row records
    const std::string words = core::tier_info_words(tiers(), kv);
    const std::string ple = m_.ple_io()[0] ? std::string(" ple_io=") + m_.ple_io() : std::string();
    return (words.empty() ? kv + " " + program::spill_words({}) : words) + ple;   // no tier: every expert is on the card, none read from the file
}

// SLEEP / WAKE: the tiers' card slots go back to each card (every expert keeps its RAM copy and its slot is remembered), and
// return at the wake. The latent caches, the rings and the drafter's rows are conversation state and stay.
model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    const core::OnDevice on(m_.device());
    std::string e;
    const int nc = split_ ? 2 : 1;
    for (int c = 0; c < nc; ++c)
        if (!tier_of(c)) return {model::Status::Error, "hy4flash: the expert tier is not open"};
    expert_slots = 0;
    for (int c = 0; c < nc; ++c) {
        ToCard tc(*this, c);
        cudaStreamSynchronize(stream_);
        if (low) {
            tier_->lend_all();
        } else {
            if (!tier_->reclaim(e, /*restore=*/true)) return {model::Status::Error, "hy4flash: " + e};
            tier_->grow();
        }
        expert_slots += tier_->gpu_slots();
    }
    return {};
}

model::Result Session::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    const core::OnDevice on(m_.device());
    std::string e;
    const int nc = split_ ? 2 : 1;
    for (int c = 0; c < nc; ++c)
        if (!tier_of(c)) return {model::Status::Error, "hy4flash: the expert tier is not open"};
    expert_slots = 0;
    for (int c = 0; c < nc; ++c) {
        ToCard tc(*this, c);
        cudaStreamSynchronize(stream_);
        if (!tier_->replan(mib, e)) return {model::Status::Error, "hy4flash: " + e};
        expert_slots += tier_->gpu_slots();
    }
    return {};
}

size_t Session::running_bytes() const {
    size_t n = RopeTrack::checkpoint_bytes(m_.context());
    for (int l = 0; l < g_.n_layers; ++l) n += g_.swa[(size_t) l] ? ring_bytes() : 2 * raw_bytes();
    return n;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    const core::OnDevice on(m_.device());
    if (pos < 0 || pos > m_.context()) return {model::Status::Error, "hy4flash: checkpoint past the context"};
    if (save && !active_state_) return {model::Status::Error, "hy4flash: dormant slot has no running state"};
    if (!save) {
        std::string e;
        if (!ensure_slot_active(e)) return {model::Status::Error, "hy4flash: " + e};
    }
    if (save && (int64_t) hist_.size() - pos > kSwaStep)
        return {model::Status::Error, "hy4flash: the rings have moved on more than " + std::to_string(kSwaStep) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "hy4flash: a checkpoint past the session's position"};
    if (save) {
        if (pos > cells_valid_ || !rope_.save_checkpoint(pos, st.head))
            return {model::Status::Error, "hy4flash: invalid checkpoint positions"};
    } else {
        st.head.resize(RopeTrack::checkpoint_bytes(pos));
    }
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {   // card 0's pieces, card 1's as the peer's
        ToCard lc(*this, c);
        std::vector<core::DeviceRegion>& to = c == 0 ? st.regions : st.peer_regions;
        for (int l = 0; l < g_.n_layers; ++l) {
            if (m_.card_of(l) != c) continue;
            if (g_.swa[(size_t) l]) {
                to.push_back({cache_[(size_t) l], ring_bytes()});
            } else {
                to.push_back({ival_[(size_t) l], raw_bytes()});
                to.push_back({igate_[(size_t) l], raw_bytes()});
            }
        }
    }
    set_card(0);
    st.stream = stream_;
    if (split_) { st.peer_stream = cs_[1].stream; st.peer_device = m_.card_device(1); }
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    if (pos < 0 || pos > cells_valid_ || !rope_.restore_checkpoint(head, RopeTrack::checkpoint_bytes(pos), pos))
        return {model::Status::Error, "hy4flash: invalid restored positions"};
    cells_valid_ = pos;
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    rope_on_ = rope_.has_image();
    rope_uploaded_ = 0;
    dfly_.invalidate();   // DFLY HOOK
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    int sparse = 0;
    for (int l = 0; l < g_.n_layers; ++l) sparse += !g_.swa[(size_t) l];
    return ctxp::cache_bytes(positions, sparse, m_.cache_format());
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    const auto* src = dynamic_cast<const Session*>(&from);
    if (!src || src == this || &src->m_ != &m_ || positions < 0 || positions > m_.context() ||
        positions > src->backed_ || positions > src->cells_valid_ || split_ != src->split_ || cut_ != src->cut_ ||
        cache_.size() != src->cache_.size() || ipool_.size() != src->ipool_.size()) return false;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        if (!cache_[(size_t) l] || !src->cache_[(size_t) l] || !ipool_[(size_t) l] || !src->ipool_[(size_t) l]) return false;
    }
    return true;
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions))
        return {model::Status::Refused, "hy4flash: incompatible positional cache copy"};
    auto& src = static_cast<Session&>(from);
    const auto stream = [](const Session& s, int c) {
        return !s.split_ || s.card_ == c ? s.stream_ : s.cs_[(size_t) c].stream;
    };
    core::CellCopyPlan plan;
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {
        const int dev = m_.card_device(c);
        for (Session* owner : {this, &src}) {
            const bool live = !owner->split_ || owner->card_ == c;
            const auto& card = owner->cs_[(size_t) c];
            plan.add_stream(dev, stream(*owner, c));
            plan.add_stream(dev, live ? owner->copy_ : card.copy);
            plan.add_stream(dev, live ? owner->ids_st_ : card.ids_st);
            plan.add_stream(dev, live ? owner->ra_st_ : card.ra_st);
        }
    }
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const int c = m_.card_of(l), dev = m_.card_device(c);
        plan.rows(cache_[(size_t) l], src.cache_[(size_t) l], (size_t) sparse_row_bytes(), positions,
                  0, 0, dev, stream(*this, c), stream(src, c));
        // Only complete pools are read; the checkpoint owns the partial pool's uncompressed rows.
        plan.rows(ipool_[(size_t) l], src.ipool_[(size_t) l], (size_t) g_.idx_dim * sizeof(uint16_t),
                  positions / g_.idx_pool, 0, 0, dev, stream(*this, c), stream(src, c));
    }
    std::string err;
    if (!plan.valid(err) || !src.join_moe(err) || !join_moe(err) || !plan.drain(err))
        return {model::Status::Error, err};
    if (model::Result backed = kv_back(positions); !backed.ok()) return backed;
    cells_valid_ = 0;
    if (!plan.copy(err)) return {model::Status::Error, err};
    cells_valid_ = positions;
    drain_prefetch();
    drain_next_engram();
    rope_uploaded_ = 0;
    dfly_.invalidate();
    return {};
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    const core::OnDevice on(m_.device());
    if (positions < 0 || positions > backed_) return {model::Status::Error, "hy4flash: positions that were never run"};
    cudaStreamSynchronize(stream_);
    if (split_) cudaStreamSynchronize(cs_[1].stream);
    kv.clear();
    const size_t rb = (size_t) sparse_row_bytes(), pools = (size_t) (positions / g_.idx_pool + 1), pb = (size_t) g_.idx_dim * 2;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        ToCard lc(*this, m_.card_of(l));   // a cache's bytes are read on the card they live on
        core::ConversationKv k;
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.pooled_rows = (int64_t) pools;
        k.idx_dim = g_.idx_dim;
        k.k.resize_for_overwrite((size_t) positions * rb);
        k.pooled.resize_for_overwrite(pools * pb);
        // the pooled keys as far as the positions back them (the partial group's key past them is never read: zeros)
        const size_t pooled_backed = std::min(k.pooled.size(), pool_backed_bytes(backed_));
        const auto down = [&](const uint8_t* dev, core::ConversationBuffer& to, size_t bytes, cudaMemcpyKind kind) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                if (at >= bytes) { std::memset(p, 0, n); return true; }
                const size_t c = std::min(n, bytes - at);
                if (c < n) std::memset(p + c, 0, n - c);
                return basalt::core::device_copy(p, dev + at, c, kind) == cudaSuccess;
            });
        };
        const cudaMemcpyKind cache_kind = m_.kv_host_vmm() ? cudaMemcpyDefault : cudaMemcpyDeviceToHost;
        if (!down(cache_[(size_t) l], k.k, k.k.size(), cache_kind) ||
            !down((const uint8_t*) ipool_[(size_t) l], k.pooled, pooled_backed, cudaMemcpyDeviceToHost))
            return {model::Status::Error, "hy4flash: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    const core::OnDevice on(m_.device());
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "hy4flash: positions past the context"};
    std::string e;
    if (!ensure_slot_active(e)) return {model::Status::Error, "hy4flash: " + e};
    if (!ensure_positions(positions, e))
        return {grow_failed_ ? model::Status::Refused : model::Status::Error, "hy4flash: " + e, grow_host_pressure_};
    cudaStreamSynchronize(stream_);
    if (split_) cudaStreamSynchronize(cs_[1].stream);   // both cards' caches take the restored rows
    const int64_t pools = positions / g_.idx_pool + 1;
    const size_t k_bytes = (size_t) positions * (size_t) sparse_row_bytes();
    const size_t p_bytes = (size_t) pools * (size_t) g_.idx_dim * 2;
    cells_valid_ = 0;
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        ToCard lc(*this, m_.card_of(l));   // a cache's bytes are written on the card they live on
        if (i >= kv.size() || kv[i].format != cell_format() || kv[i].page_size != 1 || kv[i].cells != positions ||
            kv[i].pooled_rows != pools || kv[i].idx_dim != g_.idx_dim ||
            kv[i].k.size() < k_bytes || kv[i].pooled.size() < p_bytes)
            return {model::Status::Error, "hy4flash: a parked conversation has other caches"};
        const auto up = [&](uint8_t* dev, const core::ConversationBuffer& from, size_t bytes, cudaMemcpyKind kind) {
            return from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) { return basalt::core::device_copy(dev + at, p, n, kind) == cudaSuccess; });
        };
        const cudaMemcpyKind cache_kind = m_.kv_host_vmm() ? cudaMemcpyDefault : cudaMemcpyHostToDevice;
        if (!up(cache_[(size_t) l], kv[i].k, k_bytes, cache_kind) ||
            !up((uint8_t*) ipool_[(size_t) l], kv[i].pooled, std::min(p_bytes, pool_backed_bytes(backed_)), cudaMemcpyHostToDevice))
            return {model::Status::Error, "hy4flash: writing a cache back failed"};
        ++i;
    }
    rope_.clear();
    rope_on_ = false;
    rope_uploaded_ = 0;
    dfly_.invalidate();   // DFLY HOOK
    cells_valid_ = positions;
    return {};
}

}  // namespace basalt::models::hy4flash
