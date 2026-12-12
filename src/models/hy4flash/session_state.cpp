// src/models/hy4flash/session_state.cpp - Session state: KV back, trim and pool, expert counts and map, info words, memory limits, running state and cell save and restore.
#include "models/hy4flash/session_internal.hpp"

namespace basalt::models::hy4flash {

// ---- the KV pool (model/adapter.hpp): each card's latent caches, pooled keys and slot state back from that card's pool
model::Result Session::kv_back(int64_t positions) {
    const core::OnDevice on(m_.device());
    if (positions > m_.context()) return {model::Status::Refused, "hy4flash: positions past the context"};
    std::string e;
    if (!ensure_positions(positions, e)) return {grow_failed_ ? model::Status::Refused : model::Status::Error, "hy4flash: " + e};
    if (positions > 0 && !ensure_slot_active(e)) return {model::Status::Error, "hy4flash: " + e};
    return {};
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
}

std::string Session::kv_pool_line() const {
    char line[200];
    const core::KvPool& p = m_.kv_pool(0).pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) kv_bytes() / 1048576.0);
    return line;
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

Session::ExpertCounts Session::expert_counts() const {
    ExpertCounts n;
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {
        const core::ExpertTier* t = tier_of(c);
        if (!t) continue;
        n.hits += t->hits();
        n.lookups += t->lookups();
        n.offloaded += t->offloaded();
        n.files += t->file_lookups();
    }
    return n;
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    std::vector<CardExperts> out;
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {
        const core::ExpertTier* t = tier_of(c);
        if (!t) continue;
        for (const core::ExpertTier::CardSlots& s : t->slots_by_card()) out.push_back({s.device, s.slots, s.bytes});
    }
    return out;
}

// the conversation's memory as its pools back it now
int64_t Session::kv_bytes() const {
    uint64_t n = 0;
    for (const core::PooledKv& p : pk_) n += p.backing();
    return (int64_t) n;
}

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    bool any = false;
    std::vector<uint8_t> pair_home;
    std::vector<uint32_t> lookups;
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {
        core::ExpertTier* t = tier_of(c);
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

std::string Session::info_words() const {
    const std::string kv = m_.cache_fp8() ? "kv=fp8" : "kv=fp16";   // what a community row records
    int64_t slots = 0, primary = 0, ram_mib = 0;
    program::ExpertSpill spill{};
    bool any = false;
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {
        const core::ExpertTier* t = tier_of(c);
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
               : kv + " " + program::spill_words({});   // no tier: every expert is on the card, none read from the file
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
    size_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l) n += g_.swa[(size_t) l] ? ring_bytes() : 2 * raw_bytes();
    return n;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    const core::OnDevice on(m_.device());
    if (pos < 0) return {model::Status::Error, "hy4flash: negative checkpoint position"};
    if (save && !active_state_) return {model::Status::Error, "hy4flash: dormant slot has no running state"};
    if (!save) {
        std::string e;
        if (!ensure_slot_active(e)) return {model::Status::Error, "hy4flash: " + e};
    }
    if (save && (int64_t) hist_.size() - pos > kSwaStep)
        return {model::Status::Error, "hy4flash: the rings have moved on more than " + std::to_string(kSwaStep) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "hy4flash: a checkpoint past the session's position"};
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

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (pos < 0) return {model::Status::Error, "hy4flash: negative restored position"};
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    rope_.rewind(pos);
    rope_on_ = rope_.has_image();
    rope_uploaded_ = rope_on_ ? std::min(rope_uploaded_, pos) : 0;
    dfly_.invalidate();   // DFLY HOOK
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    int sparse = 0;
    for (int l = 0; l < g_.n_layers; ++l) sparse += !g_.swa[(size_t) l];
    return ctxp::cache_bytes(positions, sparse, fp8()) * (f32() ? 2 : 1);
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
        const auto down = [&](const uint8_t* dev, core::ConversationBuffer& to, size_t bytes) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                if (at >= bytes) { std::memset(p, 0, n); return true; }
                const size_t c = std::min(n, bytes - at);
                if (c < n) std::memset(p + c, 0, n - c);
                return basalt::core::device_copy(p, dev + at, c, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        if (!down(cache_[(size_t) l], k.k, k.k.size()) || !down((const uint8_t*) ipool_[(size_t) l], k.pooled, pooled_backed))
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
    if (!ensure_positions(positions, e)) return {grow_failed_ ? model::Status::Refused : model::Status::Error, "hy4flash: " + e};
    cudaStreamSynchronize(stream_);
    if (split_) cudaStreamSynchronize(cs_[1].stream);   // both cards' caches take the restored rows
    const int64_t pools = positions / g_.idx_pool + 1;
    const size_t k_bytes = (size_t) positions * (size_t) sparse_row_bytes();
    const size_t p_bytes = (size_t) pools * (size_t) g_.idx_dim * 2;
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        ToCard lc(*this, m_.card_of(l));   // a cache's bytes are written on the card they live on
        if (i >= kv.size() || kv[i].format != cell_format() || kv[i].page_size != 1 || kv[i].cells != positions ||
            kv[i].pooled_rows != pools || kv[i].idx_dim != g_.idx_dim ||
            kv[i].k.size() < k_bytes || kv[i].pooled.size() < p_bytes)
            return {model::Status::Error, "hy4flash: a parked conversation has other caches"};
        const auto up = [&](uint8_t* dev, const core::ConversationBuffer& from, size_t bytes) {
            return from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) { return basalt::core::device_copy(dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess; });
        };
        if (!up(cache_[(size_t) l], kv[i].k, k_bytes) ||
            !up((uint8_t*) ipool_[(size_t) l], kv[i].pooled, std::min(p_bytes, pool_backed_bytes(backed_))))
            return {model::Status::Error, "hy4flash: writing a cache back failed"};
        ++i;
    }
    rope_.clear();
    rope_on_ = false;
    rope_uploaded_ = 0;
    dfly_.invalidate();   // DFLY HOOK
    return {};
}

}  // namespace basalt::models::hy4flash
