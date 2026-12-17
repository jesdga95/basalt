// src/models/inkling2/session_state.cpp - a session's cache state: positions, trims, copies, saved cells, KV room and the experts' counts.
#include "models/inkling2/session_internal.hpp"

namespace basalt::models::inkling2 {

// False once a cache's backing could not be confirmed (a clear or a release): the model stops then.
bool Session::caches_usable() {
    bool ok = dspark_.usable();   // DSPARK HOOK
    for (const core::PooledKv& p : pooled_) ok = ok && p.usable();
    if (!ok && !m_.wedged()) {
        m_.wedge();
        basalt::log::error("basalt inkling2", "a cache's device memory could not be confirmed: every later request is refused");
    }
    return ok;
}

// The positions every full-attention cache backs: the visits' and the drafter's full layers'.
void Session::count_backed() {
    backed_ = m_.context();
    for (const core::PooledKv& p : pooled_)   // the positions the mapped granules hold
        if (!p.empty()) backed_ = std::min(backed_, (int64_t) (p.cell_backing() / p.position_bytes()));
    if (dspark_.on()) backed_ = std::min(backed_, std::max<int64_t>(0, dspark_.backed_cells() - kDsBlock));
}

// The decode read-ahead's saved expert addresses (rec_blobs_, written by the window before) are dropped once a copy has
// moved or gone since: their memory may hold another expert or be unmapped. The epoch counts as seen once the drop is
// queued.
bool Session::drop_stale_read_ahead(std::string& err) {
    const uint64_t epoch = m_.placement_epoch();
    if (seen_epoch_ == epoch) return true;
    if (cudaMemsetAsync(rec_n_, 0, (size_t) g_.visits.size() * 4, stream_) != cudaSuccess) {
        err = "inkling2: the read-ahead records could not be dropped";
        return false;
    }
    seen_epoch_ = epoch;
    return true;
}

// The KV pool: before a run reaches `positions`, the full visits' caches and the drafter's full layers back them from
// their card's pool (in steps of an allocation granule of the visits' caches), and when the card has no room the RAM
// experts' card copies go back to RAM first, the lowest ranked first, until the grow leaves the effective reserve
// (held_free) free by the counted room, as far as copies remain: best effort. False when the pool is short (nothing
// changes then), or when even without any copy the card has no room.
bool Session::ensure_positions(int64_t positions, std::string& err) {
    if (positions <= backed_) return true;
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
    const int64_t target = std::min<int64_t>(m_.context(), (positions + kv_step() - 1) / kv_step() * kv_step());
    // without --vram-reserve-mib a slot that takes a conversation beside another one counts its window graphs at their
    // cap (InklingModel::slots_holding): the keep counts one slot's
    const bool takes = !holding_;
    const uint64_t graph_room = takes && !m_.spare_given() && m_.slots_holding() > 0
                                    ? (uint64_t) kWindowGraphs * kWindowGraphMiB * kPlanMiB : 0;
    uint64_t grow = grow_bytes(target, positions) + graph_room;
    const uint64_t keep_free = m_.held_free(m_.elastic_keep());
    const int64_t at = backed_;
    // the pool first: a short pool changes nothing
    for (int c = 0; c < m_.cards(); ++c)
        if (const uint64_t need = grow_on(c, target, positions); need > m_.kv_pool(c).pool.free()) {
            err = "the KV pool has no room for " + std::to_string(target) + " positions in this slot (" +
                  std::to_string(m_.kv_pool(c).pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    // the copies go back until the grow leaves the reserve free by the counted room (the caches take the reserve itself
    // only once no copy is left: the reserve is the copies' target, not a floor the caches stop at)
    const int64_t before = m_.card_copies();
    const auto make_room = [&] {   // false: a demote failed (the model is wedged then)
        if (give_back(grow + keep_free, [&] { return m_.room(); }, [&] { return m_.promoted(); },
                      [&](uint64_t b, uint64_t& freed) { return feed_heat() && m_.demote(b, freed); }))
            return true;
        err = "the caches cannot grow: the expert copies could not go back to RAM";
        return false;
    };
    const auto log_grow = [&](bool ok) {
        if (m_.card_copies() != before || m_.wedged())
            m_.log_copy_change(((ok ? "cache grow to " : "cache grow failed for ") + std::to_string(target) + " positions at " +
                                std::to_string(at)).c_str(), before, grow);
    };
    if (!make_room()) {
        log_grow(false);
        return false;
    }
    uint64_t backing0 = backing_bytes();
    bool out_of_memory = false;   // the failure was the device lacking the memory, nothing left half done
    const auto map = [&] {
        for (int c = 0; c < m_.cards(); ++c) {
            if (pooled_[c].empty()) continue;
            const core::OnDevice on(m_.card_device(c));
            bool refused = false;
            if (!pooled_[c].back(target, m_.kv_pool(c), nullptr, refused, err)) {
                out_of_memory = pooled_[c].out_of_memory();
                return false;
            }
        }
        // DSPARK HOOK: the drafter's full layers, counted in the main card's pool
        core::SharedKvPool& p0 = m_.kv_pool(0);
        const uint64_t want = dspark_.grow_bytes(target, positions), d0 = dspark_.backing_bytes();
        {
            const std::lock_guard<std::mutex> lk(p0.mu);
            if (!p0.pool.take(want)) {
                err = "the KV pool has no room for the drafter's cells";
                return false;
            }
        }
        const bool ok = dspark_.ensure(target, positions, err);
        if (const uint64_t got = dspark_.backing_bytes() - d0; got < want) {
            const std::lock_guard<std::mutex> lk(p0.mu);
            p0.pool.give(want - got);
        }
        if (ok) return true;
        out_of_memory = dspark_.out_of_memory();
        return false;
    };
    bool mapped = map();
    if (mapped) m_.grow_mapped();
    if (!mapped && out_of_memory && caches_usable()) {
        // The card has less free memory than placement counted (another program, or graphs and modules past the spare
        // took it). As without the count: read the card again, send copies back for the grow and try once more. From
        // here placement depends on that reading, which the line says once for each episode of refusals.
        if (m_.grow_short())
            basalt::log::warn("basalt inkling2", "elastic spill: placement changed by a memory shortage at position %lld (%s)",
                              (long long) at, err.c_str());
        m_.sync_room();
        backing0 = backing_bytes();   // the reading includes what the first try mapped
        grow = grow_bytes(target, positions) + graph_room;    // and the retry needs only what it left
        if (make_room()) {
            err.clear();
            mapped = map();
        }
    }
    m_.account((int64_t) backing_bytes() - (int64_t) backing0);
    log_grow(mapped);
    count_backed();
    if (!mapped) {   // no room even with every copy back: this request is refused, as when the context does not fit
        caches_usable();
        err = "the caches cannot grow to " + std::to_string(target) + " positions: " + err;
        return false;
    }
    if (positions > backed_) {
        err = "the caches do not back the requested positions";
        return false;
    }
    if (takes) {
        holding_ = true;
        graph_room_ = graph_room;
        ++m_.slots_holding();
        m_.account((int64_t) graph_room);
    }
    return true;
}

// The caches give their pools back what lies past `keep` positions.
bool Session::trim_to(int64_t keep) {
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
    const uint64_t base = backing_bytes(), d0 = dspark_.backing_bytes();
    const int64_t backed_keep = keep <= 0 ? 0 : std::max(keep, kv_floor());   // 0: the conversation left, the rings too
    for (int c = 0; c < m_.cards(); ++c)
        if (!pooled_[c].empty()) {
            const core::OnDevice on(m_.card_device(c));
            pooled_[c].trim(backed_keep, m_.kv_pool(c));
        }
    dspark_.trim(keep);
    if (const uint64_t d1 = dspark_.backing_bytes(); d1 < d0) {   // DSPARK HOOK
        const std::lock_guard<std::mutex> lk(m_.kv_pool(0).mu);
        m_.kv_pool(0).pool.give(d0 - d1);
    }
    m_.account((int64_t) backing_bytes() - (int64_t) base);
    if (backed_keep == 0 && holding_) {   // the conversation left: its window graphs with it, and their count
        cudaStreamSynchronize(stream_);
        graphs_.clear();
        m_.account(-(int64_t) graph_room_);
        graph_room_ = 0;
        holding_ = false;
        --m_.slots_holding();
    }
    count_backed();
    if ((int64_t) hist_.size() > keep) hist_.resize((size_t) keep);
    return caches_usable();
}

// ---- the copies' ranking: the lookups of the rows the windows keep (decode_kept), and of prompt rows read through the
// decode path, a per-visit kernel each (heat_fold), summed over the sessions at each placement change.
void Session::fold_rows(int rows, cudaStream_t st, int row0) {
    win_rows_ = 0;
    if (rows <= 0) return;
    heat_fold(win_ids_ + (size_t) row0 * g_.n_used, visit_layer_, (int) g_.visits.size(), sh_->max_rows, rows, g_.n_used,
              g_.n_expert, heat_tally_, st ? st : stream_);
    heat_rows_ += rows;
}

bool Session::feed_heat() {
    if (m_.wedged()) return false;
    if (!heat_tally_) return true;
    const auto& owners = sh_->heat_sessions;
    for (Session* o : owners)
        if (!o->settle_hits()) return false;
    std::vector<std::vector<uint32_t>> samples(owners.size());
    for (size_t i = 0; i < owners.size(); ++i) {
        Session& o = *owners[i];
        samples[i].resize((size_t) expert_pairs());
        if (core::window_sync::host_sync(o.stream_) != cudaSuccess ||
            basalt::core::device_copy(samples[i].data(), o.heat_tally_, samples[i].size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            m_.wedge();   // no ranking from a partial sample
            basalt::log::error("basalt inkling2", "expert lookup counters could not be read; restart the engine");
            return false;
        }
    }
    std::vector<uint32_t> delta((size_t) expert_pairs(), 0u);
    int64_t rows = 0;
    for (size_t i = 0; i < owners.size(); ++i) {
        Session& o = *owners[i];
        o.heat_last_.resize(delta.size(), 0u);
        for (size_t pair = 0; pair < delta.size(); ++pair) delta[pair] += samples[i][pair] - o.heat_last_[pair];   // wraps
        o.heat_last_ = std::move(samples[i]);
        rows += o.heat_rows_;
        o.heat_rows_ = 0;
    }
    if (rows > 0) m_.learn(delta, rows);
    return true;
}

int64_t Session::next_rebalance_after(int64_t pos) const {
    int64_t at = next_rebalance_;
    if (at <= pos) at += ((pos - at) / kRebalanceRows + 1) * kRebalanceRows;
    return at;
}

// Swaps copies for hotter RAM experts at position `at`: a request's start (the next one kRebalanceRows later), or a decode
// window at a scheduled position.
void Session::rebalance_copies(int64_t at, bool request) {
    if (m_.wedged()) return;
    next_rebalance_ = request ? at + kRebalanceRows : next_rebalance_after(at);
    if (!rebalances() || !feed_heat()) return;
    const int64_t before = m_.card_copies();
    const int n = m_.rebalance(kRebalanceSwaps);   // paid copies only; the loan stays
    if (n > 0 || m_.wedged()) m_.log_copy_change(("rebalance at " + std::to_string(at) + " (" + std::to_string(n) + " swaps)").c_str(), before, 0, true);
}

// `at`: the prompt's position (-1: a sleep)
bool Session::recall_loan(int64_t at) {
    if (m_.wedged()) return false;
    if (m_.loaned() > 0 && !settle_hits()) return false;
    return m_.recall_loan(stream_, at < 0 ? std::string("prompt loan recall at sleep") : "prompt loan recall at " + std::to_string(at));
}

Served Session::served(int l, int e) const {
    if (m_.on_card(l, e)) return Served::Card;
    if (m_.on_loan(l, e)) return Served::Loan;
    return m_.peer_held(l, e) ? Served::Peer : Served::Ram;
}

// Banks the lookups so far where their experts were: runs before every placement change, so a lookup counts where it
// was served, not where its expert is later.
bool Session::settle_hits() {
    if (!m_.has_spill() || !ex_tally_) return true;
    tally_dirty_ = true;
    if (!refresh_tally()) {
        m_.wedge();
        basalt::log::error("basalt inkling2", "expert lookup counters could not be read; restart the engine");
        return false;
    }
    hits_.settle(tally_h_, g_.n_expert, [&](int l, int e) { return served(l, e); });
    return true;
}

// A conversation starts over (a prompt at position 0, `at`), or resumes at `at` needing at most half the positions its
// caches back (resume_trims): the caches give back the cells past what the prompt needs (never below the base), and the
// RAM experts come back to the card while it has room. Any other resume leaves both as they are.
bool Session::restart_positions(int64_t positions, int64_t at) {
    const int64_t keep = kept_positions(positions, kv_step(), kv_step(), m_.context());
    if (at > 0 && !resume_trims(keep, backed_)) return true;
    if (!feed_heat()) return false;
    if (keep < backed_ && !trim_to(keep)) return false;
    if (m_.promoted() < m_.spill().spilled && !m_.lent()) {
        const int64_t before = m_.card_copies();
        const uint64_t grow = grow_bytes(keep, keep);
        m_.promote(m_.held_free(m_.elastic_keep()) + grow);
        m_.note_shortage("position " + std::to_string(at));
        m_.log_copy_change(at == 0 ? "new conversation" : ("resume at " + std::to_string(at)).c_str(), before, grow);
    }
    return !m_.wedged();
}

size_t Session::running_bytes() const {
    size_t n = 0;
    for (const VisitCache& c : vc_) n += (c.ring ? 2 * kv_bytes_of(c) : 0) + conv_ring_bytes();
    return n + dspark_.running_bytes();   // DSPARK HOOK
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (save && stale_) return stale();
    if (save && (int64_t) hist_.size() - pos > kWindowRows)
        return {model::Status::Error, "inkling2: the rings have moved on more than " + std::to_string(kWindowRows) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "inkling2: a checkpoint past the session's position"};
    st.head.clear();
    st.regions.clear();
    st.peer_regions.clear();
    const size_t kv_ring = (size_t) kConvRing * kKvHeads * kHeadDim * 4, e_ring = (size_t) kConvRing * g_.n_embd * 4;
    for (size_t i = 0; i < vc_.size(); ++i) {   // the second card's visits go with its stream
        const VisitCache& c = vc_[i];
        std::vector<core::DeviceRegion>& to = slot_card_[i] ? st.peer_regions : st.regions;
        if (c.ring) {   // the cells the positions up to pos + kWindowRows sit in: the ring's first ones until it wraps
            const size_t cells = (size_t) std::min<int64_t>(c.cap, pos + kWindowRows);
            const size_t rb = visit_row_bytes(true);
            to.push_back({c.k, (size_t) kKvHeads * cells * rb});
            to.push_back({c.v, (size_t) kKvHeads * cells * rb});
        }
        to.push_back({c.k_ring, kv_ring});
        to.push_back({c.v_ring, kv_ring});
        to.push_back({c.a_ring, e_ring});
        to.push_back({c.m_ring, e_ring});
    }
    dspark_.running_state(pos, save, st);   // DSPARK HOOK
    st.stream = stream_;
    if (lane_[1].stream) {
        st.peer_stream = lane_[1].stream;
        st.peer_device = lane_[1].device;
    }
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    if (!dspark_.running_restored(pos, head))
        return {model::Status::Error, "inkling2: restoring the drafter's state failed"};
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    stale_ = false;   // the rings are the checkpoint's again
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (const VisitCache& c : vc_)
        if (!c.ring) n += 2 * (size_t) positions * cell_bytes();
    return n + dspark_.cells_bytes(positions);   // DSPARK HOOK
}

// A full-attention visit's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run.
model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (stale_) return stale();
    if (m_.wedged()) return wedged();
    if (positions < 0 || positions > backed_) return {model::Status::Error, "inkling2: positions past the backed caches"};
    const core::OnDevice on_main(m_.device());
    cudaStreamSynchronize(stream_);
    if (lane_[1].stream) cudaStreamSynchronize(lane_[1].stream);   // the second card's caches stand on its stream
    kv.clear();
    const size_t run = (size_t) positions * cell_bytes();
    for (const VisitCache& c : vc_) {
        if (c.ring) continue;
        const core::OnDevice here(m_.card_device(slot_card_[(size_t) (&c - vc_.data())]));   // the visit's caches stand on its own card
        core::ConversationKv k;
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = kKvHeads;
        k.head_dim = kHeadDim;
        k.k.resize_for_overwrite(run);
        k.v.resize_for_overwrite(run);
        const auto down = [](const void* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return basalt::core::device_copy(p, (const uint8_t*) dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        if (!down(c.k, k.k) || !down(c.v, k.v)) return {model::Status::Error, "inkling2: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    if (!dspark_.save_cells(kv, positions, stream_)) return {model::Status::Error, "inkling2: reading the drafter's cache back failed"};   // DSPARK HOOK
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (m_.wedged()) return wedged();
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "inkling2: positions past the context"};
    if (std::string e; !ensure_positions(positions, e)) return grow_failed(e);
    const core::OnDevice on_main(m_.device());
    cudaStreamSynchronize(stream_);
    if (lane_[1].stream) cudaStreamSynchronize(lane_[1].stream);   // the second card's caches stand on its stream
    const size_t run = (size_t) positions * cell_bytes();
    size_t i = 0;
    for (const VisitCache& c : vc_) {
        if (c.ring) continue;
        const core::OnDevice here(m_.card_device(slot_card_[(size_t) (&c - vc_.data())]));   // the visit's caches stand on its own card
        if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != kKvHeads ||
            kv[i].k.size() < run || kv[i].v.size() < run)
            return {model::Status::Error, "inkling2: a parked conversation has other caches"};
        const auto up = [&](void* dev, const core::ConversationBuffer& from) {
            return from.visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                return basalt::core::device_copy((uint8_t*) dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
            });
        };
        if (!up(c.k, kv[i].k) || !up(c.v, kv[i].v)) return {model::Status::Error, "inkling2: writing a cache back failed"};
        ++i;
    }
    if (dspark_.on() && !dspark_.restore_cells(kv, i, positions, stream_))   // DSPARK HOOK
        return {model::Status::Error, "inkling2: a parked conversation has no drafter cells"};
    if (i != kv.size()) return {model::Status::Error, "inkling2: a parked conversation has other caches"};
    return {};
}

// ---- the KV pool (model/adapter.hpp)
model::Result Session::kv_back(int64_t positions) {
    if (m_.wedged()) return wedged();
    if (positions > m_.context()) return {model::Status::Refused, "inkling2: positions past the context"};
    if (std::string e; !ensure_positions(positions, e)) return grow_failed(e);
    return {};
}

std::string Session::kv_pool_line() const {
    char line[200];
    const core::KvPool& p = m_.kv_pool(0).pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                  (double) p.free() / 1048576.0, (double) p.budget() / 1048576.0, (long long) backed_,
                  (double) backing_bytes() / 1048576.0);
    return line;
}

// The conversation's per-position cells (the visits' full caches and the drafter's) leave the slot's addresses and stay
// in the card's KV pool: the pool keeps counting their bytes, and another slot maps the same pages back later.
model::Result Session::detach_vram_cells(core::VramCells& out, int64_t positions) {
    if (m_.wedged()) return wedged();
    if (positions <= 0 || positions > backed_ || positions > m_.context()) return {model::Status::Error, "inkling2: positions past the backed caches"};
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
    if (!caches_usable()) return {model::Status::Error, "inkling2: the caches are unusable"};
    out = {};
    out.positions = positions;
    for (int c = 0; c < m_.cards(); ++c) {
        std::string e;
        if (!pooled_[c].detach_cells(positions, out, m_.kv_pool(c), e)) {
            // Put back what earlier cards already detached.
            size_t at = 0;
            for (int p = 0; p < c; ++p) {
                bool refused = false;
                std::string ignored;
                uint64_t taken = 0;
                pooled_[p].attach_cells(out, at, positions, m_.kv_pool(p), stream_, refused, ignored, 0, &taken);
            }
            out = {};
            return {model::Status::Error, "inkling2: " + e};
        }
    }
    {
        std::string e;
        if (!dspark_.detach_cells(out, m_.kv_pool(0), e)) {
            size_t at = 0;
            for (int c = 0; c < m_.cards(); ++c) {
                bool refused = false;
                std::string ignored;
                uint64_t taken = 0;
                pooled_[c].attach_cells(out, at, positions, m_.kv_pool(c), stream_, refused, ignored, 0, &taken);
            }
            out = {};
            return {model::Status::Error, "inkling2: " + e};
        }
    }
    count_backed();
    return {};
}

model::Result Session::attach_vram_cells(core::VramCells& in, int64_t positions) {
    if (m_.wedged()) return wedged();
    if (positions <= 0 || positions > m_.context()) return {model::Status::Error, "inkling2: positions past the context"};
    if (in.positions != positions) return {model::Status::Error, "inkling2: the detached cells hold another conversation extent"};
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
    if (!caches_usable()) return {model::Status::Error, "inkling2: the caches are unusable"};
    uint64_t taken = 0;
    size_t at = 0;
    int attached_cards = 0;
    bool dspark_attached = false;
    const uint64_t keep_free = m_.held_free(m_.elastic_keep());
    const auto rollback = [&]() {
        core::VramCells back;
        std::string ignored;
        for (int p = 0; p < attached_cards; ++p) {
            pooled_[p].detach_cells(positions, back, m_.kv_pool(p), ignored);
            pooled_[p].trim(0, m_.kv_pool(p));   // drop the fixed regions the attach mapped
        }
        if (dspark_attached) dspark_.detach_cells(back, m_.kv_pool(0), ignored);
        for (size_t k = 0; k < back.arrays.size() && k < in.arrays.size(); ++k)
            in.arrays[k] = std::move(back.arrays[k]);
    };
    for (int c = 0; c < m_.cards(); ++c) {
        bool refused = false;
        std::string e;
        uint64_t t = 0;
        if (!pooled_[c].attach_cells(in, at, positions, m_.kv_pool(c), stream_, refused, e, keep_free, &t)) {
            rollback();
            return {refused ? model::Status::Refused : model::Status::Error, "inkling2: " + e};
        }
        taken += t;
        ++attached_cards;
    }
    {
        std::string e;
        if (!dspark_.attach_cells(in, at, positions, m_.kv_pool(0), e)) {
            rollback();
            return {model::Status::Error, "inkling2: " + e};
        }
        dspark_attached = true;
    }
    if (at != in.arrays.size()) {
        rollback();
        return {model::Status::Error, "inkling2: the detached cells hold more caches than the session"};
    }
    const int64_t before = backed_;
    if (taken > 0) m_.account((int64_t) taken);
    if (!holding_) {
        const uint64_t graph_room = !m_.spare_given() && m_.slots_holding() > 0
                                        ? (uint64_t) kWindowGraphs * kWindowGraphMiB * kPlanMiB : 0;
        holding_ = true;
        graph_room_ = graph_room;
        ++m_.slots_holding();
        m_.account((int64_t) graph_room);
    }
    count_backed();
    if (backed_ < positions) {
        (void) before;
        return {model::Status::Error, "inkling2: the attached cells do not back the requested positions"};
    }
    return {};
}

bool Session::kv_back_room(int64_t positions) const {
    if (positions <= 0) return true;
    const int64_t target = std::min<int64_t>(m_.context(), (positions + kv_step() - 1) / kv_step() * kv_step());
    const bool takes = !holding_;
    const uint64_t graph_room = takes && !m_.spare_given() && m_.slots_holding() > 0
                                    ? (uint64_t) kWindowGraphs * kWindowGraphMiB * kPlanMiB : 0;
    for (int c = 0; c < m_.cards(); ++c)
        if (grow_on(c, target, positions) + graph_room > m_.kv_pool(c).pool.free()) return false;
    return true;
}

void Session::release_vram_cells(core::VramCells& in) {
    if (in.empty()) return;
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
    size_t at = 0;
    uint64_t freed = 0;
    for (int c = 0; c < m_.cards(); ++c) freed += pooled_[c].release_cells(in, at, m_.kv_pool(c));
    freed += dspark_.release_cells(in, at, m_.kv_pool(0));
    if (freed > 0) m_.account((int64_t) freed);
    in = {};
}

// Caches gave room back (idle conversations left VRAM, a request's start trimmed its cells): the copies come back while
// the card has room.
void Session::kv_room_take() {
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());   // between windows
    const uint64_t keep = m_.held_free(m_.elastic_keep());
    if (m_.wedged() || m_.room() <= keep || m_.copy_room_wanted(keep) == 0 || !feed_heat()) return;
    const int64_t before = m_.card_copies();
    m_.promote(keep);
    m_.note_shortage("caches gave room back");
    m_.log_copy_change("caches gave room back", before);
}

// ---- the console's experts: a lookup is a hit when its expert is on a GPU (the main card or the peer). With every expert
// resident that is each window's rows times the experts a row takes at each of its visits; with a spill the card's running
// counts say which experts the lookups went to, and those whose experts are in RAM are no hits
Session::ExpertCounts Session::expert_counts() const {
    if (!m_.has_spill() || !ex_tally_) return {lookups_, lookups_, 0, 0};
    if (!refresh_tally()) return {lookups_, lookups_, 0, 0};
    uint64_t loan = 0;
    const CardShare sh = lookup_share(tally_h_, loan);
    return {(int64_t) (sh.card + sh.peer), (int64_t) sh.all, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    std::vector<CardExperts> out;   // each card its layers' (the layer split spills none)
    for (int c = 0; c < m_.cards(); ++c) {
        CardExperts ce{m_.card_device(c), 0, 0};
        for (int l = 0; l < g_.n_layers; ++l)
            if (m_.card_of(l) == c) {
                ce.slots += g_.n_expert - m_.layer(l).n_spill;
                ce.bytes += (uint64_t) (g_.n_expert - m_.layer(l).n_spill) * m_.layer(l).expert_stride;
            }
        out.push_back(ce);
    }
    return out;
}

double Session::off_card_expert_share() const {
    if (!m_.has_spill() || expert_pairs() <= 0) return 0.0;
    int64_t off = m_.spill().spilled - m_.card_copies();
    for (int l = 0; l < g_.n_layers; ++l) off -= m_.peer_n(l);
    return std::clamp((double) off / (double) expert_pairs(), 0.0, 1.0);
}

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    if (!refresh_tally()) return false;
    map_.take(tally_h_, g_.n_expert, total, homes, routed);
    return true;
}

std::string Session::info_words() const {
    const std::string n = std::to_string(expert_pairs() - m_.spill().spilled);
    uint64_t ram = 0;
    for (int l = 0; l < g_.n_layers; ++l) ram += (uint64_t) m_.layer(l).n_spill * m_.layer(l).expert_stride;
    return "expert_slots=" + n + " expert_slots_primary=" + n + " ram_experts_mib=" + std::to_string(ram >> 20) + (m_.cache_nvfp4() ? " kv=nvfp4 " : m_.cache_int8() ? " kv=int8 " : m_.cache_fp8() ? " kv=fp8 " : " kv=fp16 ") +
           program::spill_words({0, expert_pairs(), 0});
}

}  // namespace basalt::models::inkling2
