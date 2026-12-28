// src/models/gemma4/session_state.cpp - a Gemma 4 session's state out of the forward: the rings' checkpoints, the full
// layers' cells, the KV pool's growth and trim, and the expert counts.
#include "models/gemma4/session_internal.hpp"

namespace basalt::models::gemma4 {

size_t Session::running_bytes() const {
    size_t n = 0;
    std::array<bool, 2> done{};
    for (int l = 0; l < g_.n_layers; ++l) {
        if (!g_.swa[(size_t) l]) continue;
        const size_t card = (size_t) m_.card_of(l);
        if (done[card]) continue;
        done[card] = true;
        n += (size_t) g_.shape(l).window * (size_t) caches_[(size_t) l].cs;
    }
    return n;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0) return {model::Status::Error, "gemma4: negative checkpoint position"};
    if (pos > m_.context() || (save && pos > cells_valid_))
        return {model::Status::Error, "gemma4: checkpoint past valid cells"};
    if (save && stale_) return stale();
    if (save && (int64_t) hist_.size() - pos > kChunk)
        return {model::Status::Error, "gemma4: the rings have moved on more than " + std::to_string(kChunk) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "gemma4: a checkpoint past the session's position"};
    std::array<bool, 2> rings_done{};
    for (int l = 0; l < g_.n_layers; ++l)
        if (g_.swa[(size_t) l]) {
            // cells pos - window .. pos - 1 in ring order: a run to the ring's end, then its start (two pieces at every
            // position; the second is empty when the run does not wrap). Before the window fills, the cells of the
            // negative positions are ones a later row writes before it reads them. Rings side by side in one range (the
            // KV pool): the same two runs hold every window layer's cells.
            const SegKv& c = caches_[(size_t) l];
            const size_t card = (size_t) m_.card_of(l);
            if (rings_done[card]) continue;
            rings_done[card] = true;
            uint8_t* base = static_cast<uint8_t*>(c.k);   // the range's first cache
            auto& regions = card == 0 ? st.regions : st.peer_regions;
            const int64_t w = g_.shape(l).window;
            if (pos < w) {   // the ring maps only cells 0 .. pos - 1
                regions.push_back({base, (size_t) pos * c.cs});
                continue;
            }
            const int64_t first = (pos - w) % c.cap, run = std::min(w, c.cap - first);
            regions.push_back({base + (size_t) first * c.cs, (size_t) run * c.cs});
            regions.push_back({base, (size_t) (w - run) * c.cs});
        }
    st.stream = main_stream_;
    if (m_.split()) {
        st.peer_device = m_.card_device(1);
        st.peer_stream = second_stream_;
    }
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (pos < 0 || pos > cells_valid_) return {model::Status::Error, "gemma4: restored checkpoint past valid cells"};
    cells_valid_ = pos;
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    win_rows_ = 0;
    ds_.pending = 0;
    stale_ = false;
    return {};
}

bool Session::cells_plan(const Session& from, int64_t positions, core::CellCopyPlan& plan) const {
    if (&from == this || &from.m_ != &m_ || positions < 0 || positions > m_.context() ||
        positions > from.cells_valid_ || caches_.size() != from.caches_.size()) return false;
    const int cards = m_.split() ? 2 : 1;
    for (int c = 0; c < cards; ++c) {
        if (!pooled_[c].usable() || !from.pooled_[c].usable()) return false;
        if (!from.pooled_[c].empty() && positions > from.pooled_[c].backed()) return false;
        plan.add_stream(m_.card_device(c), c == 0 ? main_stream_ : second_stream_);
        plan.add_stream(m_.card_device(c), c == 0 ? from.main_stream_ : from.second_stream_);
    }
    for (int l = 0; l < g_.n_layers; ++l) {
        const SegKv& a = caches_[(size_t) l];
        const SegKv& b = from.caches_[(size_t) l];
        if (a.cap != b.cap || a.cs != b.cs || a.vcs != b.vcs) return false;
        if (g_.swa[(size_t) l]) continue;   // window cells are restored from the checkpoint's rings
        if (positions > a.cap) return false;
        const int card = m_.card_of(l);
        const cudaStream_t to = card == 0 ? main_stream_ : second_stream_;
        const cudaStream_t src = card == 0 ? from.main_stream_ : from.second_stream_;
        plan.rows(a.k, b.k, cell_bytes(l), positions, a.cs, b.cs, m_.card_device(card), to, src);
        if (!g_.shape(l).one)
            plan.rows(a.v, b.v, cell_bytes(l), positions, a.vcs, b.vcs, m_.card_device(card), to, src);
    }
    std::string err;
    return plan.valid(err);
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    const auto* src = dynamic_cast<const Session*>(&from);
    core::CellCopyPlan plan;
    return src != nullptr && cells_plan(*src, positions, plan);
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    const auto* src = dynamic_cast<const Session*>(&from);
    core::CellCopyPlan plan;
    if (src == nullptr || !cells_plan(*src, positions, plan))
        return {model::Status::NotImplemented, "gemma4: incompatible positional caches"};
    std::string err;
    if (!plan.drain(err)) {
        cells_valid_ = 0;
        return {model::Status::Error, "gemma4: " + err};
    }
    const core::OnDevice on(m_.device());
    if (model::Result r = kv_back(positions); !r.ok()) return r;
    cells_valid_ = 0;
    if (!plan.copy(err)) {
        stale_ = true;
        return {model::Status::Error, "gemma4: " + err};
    }
    cells_valid_ = positions;
    return {};
}

size_t Session::cell_bytes(int l) const {
    const LayerShape s = g_.shape(l);
    return (size_t) s.n_kv * (size_t) kv_row_bytes(s.hd, m_.kv_type());
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l)
        if (!g_.swa[(size_t) l]) n += (g_.shape(l).one ? 1 : 2) * (size_t) positions * cell_bytes(l);
    return n;
}

// A full layer's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run (V alone when its keys
// are its values).
model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (m_.split()) set_card(0);
    if (stale_) return stale();
    if (positions < 0 || positions > cells_valid_) return {model::Status::Error, "gemma4: positions past valid cells"};
    for (int c = 0; c < (m_.split() ? 2 : 1); ++c) {
        const core::OnDevice on(m_.card_device(c));
        if (cudaStreamSynchronize(c == 0 ? main_stream_ : second_stream_) != cudaSuccess)
            return {model::Status::Error, "gemma4: a cache stream failed"};
    }
    kv.clear();
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const core::OnDevice on(m_.card_device(m_.card_of(l)));
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes(l);
        core::ConversationKv k;
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = s.n_kv;
        k.head_dim = s.hd;
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes(l);
        const auto down = [&](const void* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, (uint8_t*) dev, at, n, row, cs, true);
            });
        };
        k.k.resize_for_overwrite(run);
        if (!s.one) k.v.resize_for_overwrite(run);
        if (!down(caches_[(size_t) l].k, k.k) || (!s.one && !down(caches_[(size_t) l].v, k.v)))
            return {model::Status::Error, "gemma4: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (m_.split()) set_card(0);
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "gemma4: positions past the context"};
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    cells_valid_ = 0;
    for (int c = 0; c < (m_.split() ? 2 : 1); ++c) {
        const core::OnDevice on(m_.card_device(c));
        if (cudaStreamSynchronize(c == 0 ? main_stream_ : second_stream_) != cudaSuccess)
            return {model::Status::Error, "gemma4: a cache stream failed"};
    }
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const core::OnDevice on(m_.card_device(m_.card_of(l)));
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes(l);
        if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != s.n_kv ||
            kv[i].head_dim != s.hd || kv[i].k.size() < run || (!s.one && kv[i].v.size() < run))
            return {model::Status::Error, "gemma4: a parked conversation has other caches"};
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes(l);
        const auto up = [&](void* dev, const core::ConversationBuffer& from) {
            return from.visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, n, row, cs, false);
            });
        };
        if (!up(caches_[(size_t) l].k, kv[i].k) || (!s.one && !up(caches_[(size_t) l].v, kv[i].v)))
            return {model::Status::Error, "gemma4: writing a cache back failed"};
        ++i;
    }
    if (i != kv.size()) return {model::Status::Error, "gemma4: a parked conversation has other caches"};
    cells_valid_ = positions;
    return {};
}

// ---- the KV pool (model/adapter.hpp, core/pooled_kv.hpp)
model::Result Session::kv_back(int64_t positions) {
    if (m_.split()) set_card(0);
    const int64_t want = std::min<int64_t>(positions, m_.context());
    const int cards = m_.split() ? 2 : 1;
    const std::array<int64_t, 2> old_pos{pooled_[0].backed(), pooled_[1].backed()};
    const std::array<uint64_t, 2> old_bytes{pooled_[0].backing(), pooled_[1].backing()};
    for (int c = 0; c < cards; ++c) {
        if (want <= pooled_[c].backed()) continue;
        const core::OnDevice on(m_.card_device(c));
        core::ExpertTier* tier = m_.tier(c);
        bool lent = false;
        bool lent_all = false;
        for (int attempt = 0;; ++attempt) {
            bool refused = false;
            bool query_failed = false;
            std::string err;
            bool backed_ok = false;
            {
                const std::lock_guard<std::mutex> lk(m_.kv_back_mu());
                bool room_ok = true;
                if (m_.pool_spare(c) > 0) {
                    const uint64_t need = pooled_[c].growth(want);
                    const uint64_t unmapped = pooled_[c].backed() == 0 && want > 0 ? pooled_[c].unmapped() : 0;
                    const uint64_t page_need = need > unmapped ? need - unmapped : 0;
                    const uint64_t free_res = page_need > 0 ? m_.kv_pool(c).reservoir.free_bytes() : 0;
                    const uint64_t fresh = page_need > free_res ? page_need - free_res : 0;
                    if (fresh > 0) {
                        uint64_t room = 0;
                        if (!on.ok()) {
                            err = "cannot select device " + std::to_string(m_.card_device(c));
                            (void) cudaGetLastError();
                            room_ok = false;
                            query_failed = true;
                        } else if (!m_.pool_room(c, room, err)) {
                            room_ok = false;
                            query_failed = true;
                        } else if (fresh > room) {
                            room_ok = false;
                            refused = true;
                            err = "the VRAM reserve of " + std::to_string(m_.pool_spare(c) >> 20) + " MiB stays free";
                        }
                    }
                }
                if (room_ok) backed_ok = pooled_[c].back(want, m_.kv_pool(c), m_.clear_stream(c), refused, err, 0);
            }
            if (query_failed) {
                if (lent && tier) {
                    std::string r;
                    tier->reclaim(r);
                    tier->grow();
                }
                return {model::Status::Error, m_.split() ? "gemma4: part " + std::to_string(c) + ": " + err : "gemma4: " + err};
            }
            if (backed_ok) {
                if (lent_all && tier) {
                    std::string r;
                    if (!tier->reclaim(r))
                        basalt::log::warn("basalt gemma4", "the KV caches took expert slots at %lld positions: %s",
                                          (long long) want, r.c_str());
                }
                break;   // this card is backed; the next card grows beside it
            }
            if (!pooled_[c].usable() || pooled_[c].growth(want) > m_.kv_pool(c).pool.free() || !tier || tier->frozen() ||
                tier->main_card_homes() > 0 || attempt == 3 || lent_all) {
                if (lent && tier) {
                    std::string r;
                    tier->reclaim(r);
                    tier->grow();
                }
                // back() restored its own ranges. Restore the earlier parts even if only their position count grew.
                for (int p = 0; p < c; ++p) {
                    const core::OnDevice rollback(m_.card_device(p));
                    pooled_[p].trim(old_pos[p], m_.kv_pool(p));
                }
                for (int p = 0; p <= c; ++p) {
                    if (pooled_[p].backed() != old_pos[p] || pooled_[p].backing() != old_bytes[p] || !pooled_[p].usable()) {
                        stale_ = true;
                        return {model::Status::Error, "gemma4: split KV backing rollback failed"};
                    }
                }
                return {refused ? model::Status::Refused : model::Status::Error,
                        m_.split() ? "gemma4: part " + std::to_string(c) + ": " + err : "gemma4: " + err};
            }
            core::window_sync::host_sync(c == 0 ? main_stream_ : second_stream_);
            tier->settle();
            if (attempt == 0) {
                tier->shrink();
                lent = true;
            } else if (attempt == 1 && tier->partial_lend()) {
                const uint64_t need_b = pooled_[c].growth(want);
                if (tier->lend(need_b)) lent = true;
                else {
                    tier->lend_all();
                    lent = lent_all = true;
                }
            } else {
                tier->lend_all();
                lent = lent_all = true;
            }
        }
    }
    return {};
}

// Each card's expert tier wants the slots that caches closed back (core::ExpertTier::closed_wanted), read on that
// card: a split's second part has its own tier and its own free VRAM.
uint64_t Session::kv_room_wanted(int64_t) {
    uint64_t want = 0;
    for (int c = 0; c < (m_.split() ? 2 : 1); ++c) {
        const core::OnDevice on(m_.card_device(c));
        core::ExpertTier* t = m_.tier(c);
        if (!t || t->main_card_homes() > 0) continue;
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) want += t->closed_wanted(free_b);
    }
    return want;
}

// Caches gave room back (idle conversations left VRAM, a request's start trimmed its cells): each card's closed
// slots open again, synced and reclaimed on that card.
void Session::kv_room_take() {
    for (int c = 0; c < (m_.split() ? 2 : 1); ++c) {
        const core::OnDevice on(m_.card_device(c));
        core::ExpertTier* t = m_.tier(c);
        if (!t || t->main_card_homes() > 0) continue;
        const uint64_t need = t->closed_wanted(0);
        const uint64_t closed = need > t->free_floor() ? need - t->free_floor() : 0;
        if (closed == 0) continue;
        size_t free_b = 0, total_b = 0;
        const uint64_t need_full = t->free_floor() + closed;
        const uint64_t need_one = t->free_floor() + (256ull << 20);
        if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && t->partial_lend() &&
            free_b < std::min(need_full, need_one))
            continue;
        cudaDeviceSynchronize();
        t->settle();
        std::string e;
        if (!t->reclaim(e, /*restore=*/true)) basalt::log::warn("basalt gemma4", "the expert tier stays small: %s", e.c_str());
        t->grow();
    }
}

// a slot that holds nothing gives back its rings, logits and window graphs (their memory is counted in the pool's)
void Session::kv_trim(int64_t positions) {
    cells_valid_ = std::min(cells_valid_, std::max<int64_t>(positions, 0));
    if (m_.split()) set_card(0);
    const int cards = m_.split() ? 2 : 1;
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice on(m_.card_device(c));
        if (positions <= 0) {
            cudaStreamSynchronize(c == 0 ? main_stream_ : second_stream_);
            if (c == 0) {
                graphs_.clear();
                direct_.clear();
                nocapture_.clear();
            }
            if (c == cards - 1) {
                ds_.graphs.clear();
                ds_.direct.clear();
                ds_.nocapture.clear();
                ds_.pending = 0;
            }
        }
        pooled_[c].trim(positions, m_.kv_pool(c));
    }
}

std::string Session::kv_pool_line() const {
    if (pooled_[0].empty()) return {};
    char line[280];
    constexpr double mib = 1048576.0;
    if (m_.split())
        std::snprintf(line, sizeof line, "KV pools %.0f/%.0f and %.0f/%.0f MiB free, this slot backs %lld positions (%.0f + %.0f MiB)",
                      m_.kv_pool(0).pool.free() / mib, m_.kv_pool(0).pool.budget() / mib,
                      m_.kv_pool(1).pool.free() / mib, m_.kv_pool(1).pool.budget() / mib,
                      (long long) pooled_[0].backed(), pooled_[0].backing() / mib, pooled_[1].backing() / mib);
    else
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                      m_.kv_pool().pool.free() / mib, m_.kv_pool().pool.budget() / mib,
                      (long long) pooled_[0].backed(), pooled_[0].backing() / mib);
    return line;
}

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (pooled_[0].empty()) return -1;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    const int64_t want = std::min<int64_t>(positions, m_.context());
    if (!m_.split()) return pooled_[0].fits_after(want, m_.kv_pool(), other->pooled_[0]);
    std::array<core::KvCardNeed, 2> cards;   // each part's layers from its own pool
    for (int c = 0; c < 2; ++c) {
        const core::SharedKvPool& shared = m_.kv_pool(c);
        const core::PooledKv& pk = pooled_[(size_t) c];
        const std::lock_guard<std::mutex> lk(shared.mu);
        cards[(size_t) c] = {want > pk.backed() ? pk.growth(want) : 0, shared.pool.free(), other->pooled_[(size_t) c].pool_held()};
    }
    return core::kv_pool_fits_after(cards.data(), cards.size());
}

std::vector<Session::CardKv> Session::kv_by_card() const {
    if (!m_.split()) return {{m_.device(), pooled_[0].backing()}};
    if (m_.split_on_one_card()) return {{m_.device(), pooled_[0].backing() + pooled_[1].backing()}};
    return {{m_.device(), pooled_[0].backing()}, {m_.card_device(1), pooled_[1].backing()}};
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    std::vector<CardKv> out;
    for (int c = 0; c < (m_.split() ? 2 : 1); ++c)
        if (const uint64_t held = m_.kv_pool(c).reservoir.free_bytes(); held > 0) out.push_back({m_.card_device(c), held});
    return out;
}

// the tier's lookups when experts are off the card; else every lookup is a hit
Session::ExpertCounts Session::expert_counts() const {
    ExpertCounts out;
    for (int c = 0; c < (m_.split() ? 2 : 1); ++c) {
        const core::ExpertTier* t = m_.tier(c);
        if (!t) continue;
        if (m_.experts(c)->off_card()) {
            out.hits += t->hits();
            out.lookups += t->lookups();
            out.offloaded += t->offloaded();
            out.files += t->file_lookups();
            out.peer += t->peer_lookups();
        } else {
            const int64_t n = (lookups_ / g_.n_layers) * m_.tier_n(c);
            out.hits += n;
            out.lookups += n;
        }
    }
    return out;
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    const std::array<core::ExpertTier*, 2> ts{m_.tier(0), m_.tier(1)};
    return core::tier_cards(ts);
}

}  // namespace basalt::models::gemma4
