// src/models/mistral5/session_batch.cpp - a Mistral 5 session's hooks for the batch driver (model/batch_driver.hpp): the
// running slots' windows as one forward on the shared batch scratch. The products, the router, the latent projections and
// the experts run once over every row (each row bitwise what it is in its own window: the window kernels' columns do not
// depend on each other); each segment's DeltaProduct recurrence and sparse attention run on its own session's state and
// caches (session_forward.cpp, segs_). A split runs each card's blocks on its card's stream.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/sampler_compact.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"
#include "models/mistral5/split_run.hpp"
#include <algorithm>

namespace bk = basalt::kernels;

namespace basalt::models::mistral5 {

model::BatchShared& Session::batch_shared() { return m_.batch().shared; }

// The session's last window settled and its prompt's room back, as a window of its own starts.
bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (m_.tp2()) {   // a tensor pair runs one slot: its windows are the session's own (decode_window)
        err = "--gpu-mode tensor runs no batch windows";
        return false;
    }
    if (stale_ && r.pos > 0) {
        err = "a failed read left the conversation's state unknown: start it over";
        return false;
    }
    bool refused = false;
    if (!ensure(r.pos + r.n_tokens, refused, err)) return false;   // a refusal leaves the state as it was
    if (!prompt_end(err)) return false;
    stale_ = true;   // until the window is in (batch_end)
    cells_valid_ = std::min(cells_valid_, r.pos);
    keep_restored(r.pos);
    if (!settle(r.pos, err)) return false;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    return true;
}

// Both the recurrence and the indexer read the current window's row ranges and cache addresses on device.
bool Session::batch_captured() const { return !segs_.empty() && !m_.experts()->peer(); }

// On the leader: the experts' tables follow the last window's choices, the segments and their keys' bounds (the graph's
// launches depend on them), every row's token and position to the card.
bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    m_.bump_batch_round_gen();
    if (m_.tp2()) {
        err = "--gpu-mode tensor runs no batch windows";
        return false;
    }
    for (const int32_t t : v.w.tokens)
        if (t < 0 || t >= g_.n_vocab) {
            err = "token " + std::to_string(t) + " is out of the vocabulary";
            return false;
        }
    BatchScratch& b = m_.batch();
    const int rows_cap = b.card(0).w.R;
    if (v.w.rows > rows_cap) {
        err = "a batch window of " + std::to_string(v.w.rows) + " rows (at most " + std::to_string(rows_cap) + ")";
        return false;
    }
    if (!m_.split()) {
        if (!m_.experts()->begin_window(stream_, err)) return false;
        if (!m_.experts()->launch_peers(v.w.rows, err)) {
            m_.experts()->abort_window(stream_);
            (void) cudaGetLastError();
            (void) cudaStreamSynchronize(stream_);
            (void) cudaStreamSynchronize(side_);
            return false;
        }
    } else {
        for (int c = 0; c < m_.cards(); ++c) {
            const core::OnDevice on(m_.card_device(c));
            TierExperts* ex = m_.experts(c);
            if (ex && !ex->begin_window(stream_of(c), err)) {
                SplitShared* sp = m_.split_shared();
                for (int d = c - 1; d >= 0; --d) {   // the windows begun on the cards before close again
                    const core::OnDevice off(m_.card_device(d));
                    if (TierExperts* e = m_.experts(d)) {
                        e->abort_window(stream_of(d));
                        (void) cudaGetLastError();   // best-effort close: keep its error out of the caller's own check
                    }
                    if (sp && d < (int) sp->cards.size() && sp->card(d).side) (void) cudaStreamSynchronize(sp->card(d).side);
                    (void) cudaStreamSynchronize(stream_of(d));
                }
                {   // drain the failing card's streams, though its window never began
                    const core::OnDevice onf(m_.card_device(c));
                    if (sp && c < (int) sp->cards.size() && sp->card(c).side) (void) cudaStreamSynchronize(sp->card(c).side);
                    (void) cudaStreamSynchronize(stream_of(c));
                }
                return false;
            }
        }
    }
    segs_.clear();
    any_head_ = false;
    batch_keys_ = 1;
    for (int i = 0; i < v.n; ++i) {
        Session* s = static_cast<Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        const int64_t keys = s->keys_of(sg.pos0 + sg.rows - 1);
        segs_.push_back({s, sg.row0, sg.rows, sg.pos0, keys});
        batch_keys_ = std::max(batch_keys_, keys);
        any_head_ = any_head_ || v.head[i] > 0;
    }
    // keys_of rounds up to a power of two capped at context. Only this bucket changes the indexer's grid and pitch.
    key.insert(key.end(), {(uint64_t) v.n, (uint64_t) batch_keys_, m_.experts()->off_card()});
    bool all_on_card = true;
    for (int c = 0; c < m_.cards(); ++c)
        if (TierExperts* ex = m_.experts(c)) all_on_card = all_on_card && ex->all_on_card();
    const bool same = m_.split() && m_.split_same();
    adapted_ = std::any_of(segs_.begin(), segs_.end(), [](const Seg& sg) { return sg.s->adapter_ >= 0; });  // any segment's adapter, not just the leader's
    append_batch_graph_key(key, any_head_, all_on_card, adapted_);
    for (int c = 0; c < m_.cards(); ++c) {
        BatchCard& bc = b.card(c);
        const core::OnDevice on(m_.card_device(c));
        const cudaStream_t st = stream_of(c);
        const int slot = (int) (bc.stage_n++ % kStage);
        core::window_sync::host_sync(bc.stage_ev[slot]);
        if (!(same && c > 0)) {
            int32_t* io = bc.io_h + batch_io_slot_offset(slot, bc.w.R);
            std::fill(io, io + 2 * (size_t) bc.w.R, 0);
            std::copy(v.w.tokens.begin(), v.w.tokens.end(), io);
            std::copy(v.w.positions.begin(), v.w.positions.end(), io + bc.w.R);
            if (adapted_)
                for (const Seg& sg : segs_)
                    std::fill_n(io + 2 * bc.w.R + sg.row0, sg.rows, sg.s->adapter_);
            cudaMemcpyAsync(bc.w.io, io, (size_t) (adapted_ ? 3 : 2) * (size_t) bc.w.R * 4, cudaMemcpyHostToDevice, st);
        }
        stage_row_kv(slot, false, c);
        cudaEventRecord(bc.stage_ev[slot], st);
    }
    if (!check(err)) {
        if (m_.split()) {
            SplitShared* sp = m_.split_shared();
            for (int c = 0; c < m_.cards(); ++c) {
                const core::OnDevice on(m_.card_device(c));
                if (TierExperts* ex = m_.experts(c)) ex->abort_window(err, stream_of(c));
                if (sp && c < (int) sp->cards.size() && sp->card(c).side) (void) cudaStreamSynchronize(sp->card(c).side);
                (void) cudaStreamSynchronize(stream_of(c));
            }
        } else {
            if (TierExperts* ex = m_.experts()) ex->abort_window(err, stream_);
            (void) cudaStreamSynchronize(stream_);
            (void) cudaStreamSynchronize(side_);
        }
        return false;
    }
    return true;
}

// The row tables of the segments (staging `slot`): card `card`'s local sparse-attention caches of each row, and with
// `mtp` card 0's MTP block slot only.
void Session::stage_row_kv(int slot, bool mtp, int card) {
    BatchScratch& b = m_.batch();
    BatchCard& bc = b.card(card);
    const int L = bc.row_kv_layers;
    const int nlocal = std::max(m_.sdsa_n(card), 0);
    const cudaStream_t st = stream_of(card);
    if (mtp) {
        if (L <= 0) return;
        const int idx = L - 1;
        uint8_t** h = bc.row_kv_h + (size_t) slot * (size_t) L * kBatchCap;
        for (const Seg& sg : segs_)
            for (int r = sg.row0; r < sg.row0 + sg.rows; ++r) h[(size_t) idx * kBatchCap + r] = sg.s->mtp_cache_.kv;
        cudaMemcpyAsync(bc.row_kv + (size_t) idx * kBatchCap, h + (size_t) idx * kBatchCap, (size_t) kBatchCap * sizeof(void*),
                        cudaMemcpyHostToDevice, st);
        return;
    }
    if (nlocal > 0 && bc.row_kv_h) {
        uint8_t** h = bc.row_kv_h + (size_t) slot * (size_t) L * kBatchCap;
        for (const Seg& sg : segs_) {
            const CardSession& cs = sg.s->card_state(card);
            for (int r = sg.row0; r < sg.row0 + sg.rows; ++r)
                for (int l = 0; l < nlocal && l < (int) cs.caches_.size(); ++l)
                    {
                        h[(size_t) (2 * l) * kBatchCap + r] = cs.caches_[(size_t) l].kv;
                        h[(size_t) (2 * l + 1) * kBatchCap + r] = cs.caches_[(size_t) l].idx;
                    }
        }
        cudaMemcpyAsync(bc.row_kv, h, (size_t) 2 * nlocal * kBatchCap * sizeof(void*), cudaMemcpyHostToDevice, st);
    }
    GdpSeg* gs = bc.gseg_h + (size_t) slot * basalt::kernels::kWindowSegsMax;
    for (size_t i = 0; i < segs_.size(); ++i) {
        const Session& t = *segs_[i].s;
        const CardSession& cs = t.card_state(card);
        // a one-row segment cannot be rolled back (the next call keeps its row), so its scan updates the kept state in place
        gs[i] = GdpSeg{cs.gconv_, cs.rec_in_, cs.rec_conv_, cs.rec_ab_, cs.gs_, segs_[i].rows == 1 ? cs.gs_ : cs.gs_win_,
                       segs_[i].row0, segs_[i].rows};
    }
    if (!segs_.empty())
        cudaMemcpyAsync(bc.gseg, gs, segs_.size() * sizeof(GdpSeg), cudaMemcpyHostToDevice, st);
    if (!segs_.empty() && bc.seg_of_h && bc.tap_row_h) {
        uint8_t* seg_of = bc.seg_of_h + (size_t) slot * kBatchCap;
        float** tap_row = bc.tap_row_h + (size_t) slot * kBatchCap;
        int end = 0;
        for (size_t i = 0; i < segs_.size(); ++i) {
            const Session& t = *segs_[i].s;
            for (int r = 0; r < segs_[i].rows; ++r) {
                const int wr = segs_[i].row0 + r;
                seg_of[wr] = (uint8_t) i;
                tap_row[wr] = t.tap_ + (size_t) r * g_.n_embd;
            }
            end = std::max(end, segs_[i].row0 + segs_[i].rows);
        }
        if (end > 0) {
            cudaMemcpyAsync(bc.seg_of, seg_of, (size_t) end, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(bc.tap_row, tap_row, (size_t) end * sizeof(float*), cudaMemcpyHostToDevice, st);
        }
    }
}

// On the leader: every row through the blocks (launches only), each segment's state its own session's. On a split the
// cards run like a decode window, each range on its card's batch Work and stream; card 0 finishes the head.
// Serial split batch window: one card loop over each card's batch Work and stream, hops
// between the per-card ranges, card 0 finishing the head. Direct launches only: no graph capture.
bool Session::split_batch_forward_impl(const model::BatchView& v, std::string& err) {
    SplitShared* sp = m_.split_shared();
    if (!sp) {
        err = "mistral5: the split's shared state is missing";
        return false;
    }
    BatchScratch& b = m_.batch();
    const int rows = v.w.rows;
    const int n = m_.cards();
    const int E = g_.n_embd;
    const bool same = m_.split_same();
    const auto run_body = [&](int c, Work& w, const cudaStream_t st, bool finish_head) {
        const bk::PdlScope pdl(true, true);
        if (c == 0 && !finish_head) embed_streams(m_.embedding(), w.io, rows, E, w.streams, st);
        body_range(w, rows, finish_head ? (any_head_ ? rows : 0) : 0, batch_keys_, true,
                   finish_head ? m_.block_end(0) : m_.block_begin(c),
                   finish_head ? m_.block_end(0) : m_.block_end(c), c, finish_head);
    };
    try {
        if (same) {
            const SplitShared::Card& cd0 = sp->card(0);
            Work& w = b.card(0).w;
            const cudaStream_t st0 = cd0.stream;
            for (int c = 0; c < n; ++c) {
                const core::OnDevice on(m_.card_device(c));
                run_body(c, w, st0, false);
            }
            const core::OnDevice on0(m_.card_device(0));
            run_body(0, w, st0, true);
        } else {
            for (int c = 0; c < n; ++c) {
                const core::OnDevice on(m_.card_device(c));
                const SplitShared::Card& spc = sp->card(c);
                Work& w = b.card(c).w;
                const cudaStream_t st = spc.stream;
                if (c > 0 && !sp->recv_window_hop(c - 1, w.streams, rows, st, err))
                    throw std::runtime_error(err);
                run_body(c, w, st, false);
                if (!sp->send_window_hop(c, w.streams, rows, st, err))
                    throw std::runtime_error(err);
            }
            const core::OnDevice on0(m_.card_device(0));
            const SplitShared::Card& cd0 = sp->card(0);
            Work& w = b.card(0).w;
            const cudaStream_t st = cd0.stream;
            if (!sp->recv_window_hop(n - 1, w.streams, rows, st, err))
                throw std::runtime_error(err);
            run_body(0, w, st, true);
        }
    } catch (const std::exception& e) {
        err = e.what();
        for (int c = 0; c < n; ++c) {
            const core::OnDevice on(m_.card_device(c));
            if (TierExperts* ex = m_.experts(c)) ex->abort_window(err, stream_of(c));
        }
        (void) sp->sync();
        return false;
    }
    if (!check(err)) {
        for (int c = 0; c < n; ++c) {
            const core::OnDevice on(m_.card_device(c));
            if (TierExperts* ex = m_.experts(c)) ex->abort_window(err, stream_of(c));
        }
        (void) sp->sync();
        return false;
    }
    return true;
}


// On the leader: every row through the blocks (launches only), each segment's state its own session's. On a split the
// cards run like a decode window, each range on its card's batch Work and stream; card 0 finishes the head.
bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    if (m_.tp2()) {
        err = "--gpu-mode tensor runs no batch windows";
        return false;
    }
    BatchScratch& b = m_.batch();
    if (!m_.split()) {
        Work& w = b.card(0).w;
        try {
            const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
            embed_streams(m_.embedding(), w.io, v.w.rows, g_.n_embd, w.streams, stream_);
            body(w, v.w.rows, any_head_ ? v.w.rows : 0, batch_keys_, true);
        } catch (const std::exception& e) {
            err = e.what();
            if (TierExperts* ex = m_.experts()) ex->abort_window(err, stream_);
            (void) cudaStreamSynchronize(stream_);
            (void) cudaStreamSynchronize(side_);
            return false;
        }
        if (!check(err)) {
            if (TierExperts* ex = m_.experts()) ex->abort_window(err, stream_);
            (void) cudaStreamSynchronize(stream_);
            (void) cudaStreamSynchronize(side_);
            return false;
        }
        return true;
    }
    return split_batch_forward_impl(v, err);
}

// Session i's rows back: its head rows' logits, its window's record (settled by its next call), its history.
void Session::batch_take(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    if (i == 0) {   // the leader: the experts' copies behind the window, its choices to the host for the next one
        for (int c = 0; c < m_.cards(); ++c) {
            const core::OnDevice on(m_.card_device(c));
            TierExperts* ex = m_.experts(c);
            if (!ex) continue;
            ex->issue_copies();
            ex->end_window(v.w.rows, stream_of(c));
        }
    }
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    win_pos_ = r.pos;
    win_rows_ = sg.rows;
    win_inplace_ = sg.rows == 1;
    win_conv_inplace_ = sg.rows == 1;
    win_row0_ = sg.row0;
    win_tok_.assign(r.tokens, r.tokens + r.n_tokens);
    const int h = v.head[i];
    head_rows_ = h;
    head_exact_ = true;
    batch_logits_ = nullptr;
    if (h == 0) return;
    const size_t V = (size_t) g_.n_vocab;
    batch_logits_ = m_.batch().logits + (size_t) (sg.row0 + sg.rows - h) * V;
    batch_logits_gen_ = m_.batch_round_gen();
    if (r.logits) cudaMemcpyAsync(r.logits, batch_logits_ + (size_t) (h - 1) * V, V * 4, cudaMemcpyDeviceToHost, v.stream);
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    return draw(v.reqs[i], 0, v.head[i], v.stream, err);
}

// Slot i's sampler settings, for every slot of the window, when all of them can draw in one call: each has a contiguous
// segment whose rows all take the head, a request that samples (no history, no bias or mask of its own, nothing drawn, no xtc),
// a list past the narrow path, and the same settings as slot 0 but for its seed and draw index. Each row's pick is then the
// one its own call makes.
bool Session::batch_draw_rows(const model::BatchView& v) {
    bk::SamplerParams* own = m_.batch().rows_p;
    const model::BatchWindow::Seg& s0 = v.w.segs[0];
    int total = 0;
    for (int i = 0; i < v.n; ++i) {
        const model::DecodeRequest& r = v.reqs[i];
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        if (sg.rows < 1 || v.head[i] != sg.rows || sg.row0 != s0.row0 + total || total + sg.rows > kBatchCap ||
            r.sampling == nullptr || (r.history != nullptr && r.history_len > 0))
            return false;
        total += sg.rows;
        own[i] = *r.sampling;
        own[i].logit_bias = static_cast<Session*>(v.ss[i])->draws_.bias();
        if (!bk::sampler_rows_batchable(own[i]) || bk::sampler_list_len(own[i].top_k, g_.n_vocab) <= bk::kSamplerNarrowMax ||
            (i > 0 && !bk::sampler_rows_share(own[0], own[i])))
            return false;
    }
    return true;
}

bool Session::batch_draw_together(const model::BatchView& v) { return v.n >= 2 && batch_draw_rows(v); }

// Every slot's picks in one sampler call over the window's contiguous head rows (each slot's logits are still copied to its own too).
bool Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    BatchScratch& bs = m_.batch();
    const bk::SamplerParams* own = bs.rows_p;   // as batch_draw_together left them
    uint64_t ids[2 * kBatchCap] = {};
    // sampler_wide.cuh handles up to kWideRows (8) rows in one parallel pass across w.side[], so keep
    // batches of at most 8 rows on the baseline sample_wide path with no extra host_sync.
    constexpr int kCompactBatchMinRows = 8;
    int off[kBatchCap] = {};
    uint8_t slot_of[kBatchCap] = {};
    uint8_t local_row[kBatchCap] = {};
    int total = 0;
    for (int i = 0; i < v.n; ++i) {
        Session& s = *static_cast<Session*>(v.ss[i]);
        const int h = v.head[i];
        off[i] = total;
        for (int j = 0; j < h; ++j) {
            const int t = total + j;
            ids[t] = own[i].seed;
            ids[kBatchCap + t] = own[i].counter + (uint64_t) j;
            slot_of[t] = (uint8_t) i;
            local_row[t] = (uint8_t) j;
        }
        total += h;
        s.history_len_ = 0;   // as draw() leaves them
        s.sampling_ = own[i];
    }
    bk::SamplerParams shared = own[0];
    shared.row_seeds = bs.draw_ids;
    shared.row_counters = bs.draw_ids + kBatchCap;
    if (const cudaError_t ce = cudaMemcpyAsync(bs.draw_ids, ids, sizeof(ids), cudaMemcpyHostToDevice, v.stream);
        ce != cudaSuccess) {
        err = std::string("the pick failed (draw ids copy): ") + cudaGetErrorString(ce);
        return false;
    }
    float* const logits = bs.logits + (size_t) v.w.segs[0].row0 * g_.n_vocab;
    const size_t cs_bytes = (size_t) bs.card(0).w.R * g_.n_embd * sizeof(float);
    const bool compact = total > kCompactBatchMinRows && !(shared.greedy || shared.temperature <= 0.0f) &&
                         bk::try_sample_compact(logits, total, g_.n_vocab, shared, bs.picks, bs.card(0).w.xa, cs_bytes, v.stream);
    if (compact) {
        if (const cudaError_t ce = cudaMemcpyAsync(bs.picks_h, bs.picks, (size_t) total * 4, cudaMemcpyDeviceToHost, v.stream);
            ce != cudaSuccess) {
            err = std::string("the pick failed (compact pick copy): ") + cudaGetErrorString(ce);
            return false;
        }
        if (const cudaError_t se = core::window_sync::host_sync(v.stream); se != cudaSuccess) {
            err = std::string("the pick failed (compact host sync): ") + cudaGetErrorString(se);
            return false;
        }
        int bad = 0;
        for (int t = 0; t < total; ++t)
            if (bs.picks_h[t] < 0) ++bad;
        if (bad > 0) {
            if (bad == 1) {
                for (int t = 0; t < total; ++t) {
                    if (bs.picks_h[t] >= 0) continue;
                    bk::SamplerParams row_sp = own[slot_of[t]];
                    row_sp.counter += (uint64_t) local_row[t];
                    bk::sample_tokens(logits + (size_t) t * g_.n_vocab, 1, g_.n_vocab, nullptr, 0, row_sp, bs.picks + t,
                                      v.stream);
                    if (const cudaError_t ce = cudaMemcpyAsync(bs.picks_h + t, bs.picks + t, sizeof(int32_t),
                                                               cudaMemcpyDeviceToHost, v.stream);
                        ce != cudaSuccess) {
                        err = std::string("the pick failed (compact redraw pick copy): ") + cudaGetErrorString(ce);
                        return false;
                    }
                }
            } else {
                bk::sample_tokens(logits, total, g_.n_vocab, nullptr, 0, shared, bs.picks, v.stream);
                if (const cudaError_t ce = cudaMemcpyAsync(bs.picks_h, bs.picks, (size_t) total * 4,
                                                           cudaMemcpyDeviceToHost, v.stream);
                    ce != cudaSuccess) {
                    err = std::string("the pick failed (compact redraw pick copy): ") + cudaGetErrorString(ce);
                    return false;
                }
            }
            if (const cudaError_t se = core::window_sync::host_sync(v.stream); se != cudaSuccess) {
                err = std::string("the pick failed (compact redraw host sync): ") + cudaGetErrorString(se);
                return false;
            }
        }
    } else {
        bk::sample_tokens(logits, total, g_.n_vocab, nullptr, 0, shared, bs.picks, v.stream);
        if (const cudaError_t ce = cudaMemcpyAsync(bs.picks_h, bs.picks, (size_t) total * 4, cudaMemcpyDeviceToHost, v.stream);
            ce != cudaSuccess) {
            err = std::string("the pick failed (pick copy): ") + cudaGetErrorString(ce);
            return false;
        }
    }
    for (int i = 0; i < v.n; ++i) picks[i] = bs.picks_h + off[i];
    return true;
}

bool Session::batch_end(std::optional<cudaError_t> synced) {
    bool ok = synced.has_value() && *synced == cudaSuccess;
    std::string err;
    // The driver synced only card 0's stream: drain every split card's main and side
    // streams (and the single card's side stream) before trusting any expert report
    // or publishing a segment.
    if (m_.split()) {
        if (SplitShared* sp = m_.split_shared()) {
            if (!sp->sync()) ok = false;
        } else {
            ok = false;
        }
    } else if (side_ && cudaStreamSynchronize(side_) != cudaSuccess) {
        ok = false;
    }
    for (int c = 0; c < m_.cards() && ok; ++c) {
        const core::OnDevice on(m_.card_device(c));
        TierExperts* ex = m_.experts(c);
        if (ex && ex->failed(err)) ok = false;
    }
    if (!ok) {
        for (int c = 0; c < m_.cards(); ++c) {
            const core::OnDevice on(m_.card_device(c));
            const cudaStream_t st = stream_of(c);
            TierExperts* ex = m_.experts(c);
            if (st && ex) ex->abort_window(err, st);
        }
    }
    if (ok)
        for (const Seg& sg : segs_) {
            sg.s->stale_ = false;
            sg.s->cells_valid_ = sg.pos + sg.rows;
        }
    segs_.clear();
    any_head_ = false;
    return ok;
}

}  // namespace basalt::models::mistral5
