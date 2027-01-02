// src/models/mistral5/session_batch.cpp - a Mistral 5 session's hooks for the batch driver (model/batch_driver.hpp): the
// running slots' windows as one forward on the shared batch scratch. The products, the router, the latent projections and
// the experts run once over every row (each row bitwise what it is in its own window: the window kernels' columns do not
// depend on each other); each segment's DeltaProduct recurrence and sparse attention run on its own session's state and
// caches (session_forward.cpp, segs_). Every session runs on the model's one stream.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/sampler_compact.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/tp_experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"

#include <algorithm>

namespace bk = basalt::kernels;

namespace basalt::models::mistral5 {

model::BatchShared& Session::batch_shared() { return m_.batch().shared; }

// The session's last window settled and its prompt's room back, as a window of its own starts.
bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (stale_ && r.pos > 0) {
        err = "a failed read left the conversation's state unknown: start it over";
        return false;
    }
    bool refused = false;
    if (!ensure(r.pos + r.n_tokens, refused, err)) return false;   // a refusal leaves the state as it was
    if (!prompt_end(err)) return false;
    window_cold_ = false;
    capture_ms_ = 0.0;
    stale_ = true;   // until the window is in (batch_end)
    cells_valid_ = std::min(cells_valid_, r.pos);
    keep_restored(r.pos);
    if (!settle(r.pos, err)) return false;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    return true;
}

// Both the recurrence and the indexer read the current window's row ranges and cache addresses on device.
bool Session::batch_captured() const { return !m_.tp2() && !segs_.empty() && m_.experts() && !m_.experts()->peer(); }

// On the leader: the experts' tables follow the last window's choices, the segments and their keys' bounds (the graph's
// launches depend on them), every row's token and position to the card.
bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    m_.bump_batch_round_gen();
    for (const int32_t t : v.w.tokens)
        if (t < 0 || t >= g_.n_vocab) {
            err = "token " + std::to_string(t) + " is out of the vocabulary";
            return false;
        }
    BatchScratch& b = m_.batch();
    if (v.w.rows > b.w.R) {
        err = "a batch window of " + std::to_string(v.w.rows) + " rows (at most " + std::to_string(b.w.R) + ")";
        return false;
    }
    if (m_.tp2()) {
        if (!m_.tp_experts()->begin_window(stream_, r1_.stream, m_.tp_worker(), err)) return false;
    } else {
        if (!m_.experts()->begin_window(stream_, err) || !m_.experts()->launch_peers(v.w.rows, err)) return false;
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
    if (m_.tp2()) {
        append_batch_graph_key(key, any_head_, false, false);
        const int slot = (int) (b.stage_n++ % kStage);
        BatchScratch& b1 = m_.batch(1);
        m_.tp_worker().run_pair([&] { core::window_sync::host_sync(b.stage_ev[slot]); },
                                [&] { core::window_sync::host_sync(b1.stage_ev[slot]); });
        auto stage_rank = [&](int rank, BatchScratch& br, cudaStream_t st) {
            int32_t* io = br.io_h + batch_io_slot_offset(slot, br.w.R);
            std::fill(io, io + 2 * br.w.R, 0);
            std::copy(v.w.tokens.begin(), v.w.tokens.end(), io);
            std::copy(v.w.positions.begin(), v.w.positions.end(), io + br.w.R);
            cudaMemcpyAsync(br.w.io, io, (size_t) 2 * br.w.R * 4, cudaMemcpyHostToDevice, st);
            const int L = g_.sdsa_layers() + 1;
            uint8_t** h = br.row_kv_h + (size_t) slot * L * kBatchCap;
            for (const Seg& sg : segs_)
                for (int r = sg.row0; r < sg.row0 + sg.rows; ++r)
                    for (int l = 0; l + 1 < L; ++l)
                        h[(size_t) l * kBatchCap + r] =
                            (rank == 0 ? sg.s->caches_[(size_t) l].kv : sg.s->r1_.caches[(size_t) l].kv);
            cudaMemcpyAsync(br.row_kv, h, (size_t) (L - 1) * kBatchCap * sizeof(void*), cudaMemcpyHostToDevice, st);
            GdpSeg* gs = br.gseg_h + (size_t) slot * basalt::kernels::kWindowSegsMax;
            for (size_t i = 0; i < segs_.size(); ++i) {
                const Session& t = *segs_[i].s;
                // Mirror stage_row_kv: a one-row segment's scan updates the kept state in place.
                if (rank == 0) gs[i] = GdpSeg{t.gconv_, t.rec_in_, t.rec_conv_, t.rec_ab_, t.gs_, segs_[i].rows == 1 ? t.gs_ : t.gs_win_, segs_[i].row0, segs_[i].rows};
                else gs[i] = GdpSeg{t.r1_.gconv, t.r1_.rec_in, t.r1_.rec_conv, t.r1_.rec_ab, t.r1_.gs, segs_[i].rows == 1 ? t.r1_.gs : t.r1_.gs_win, segs_[i].row0, segs_[i].rows};
            }
            cudaMemcpyAsync(br.gseg, gs, segs_.size() * sizeof(GdpSeg), cudaMemcpyHostToDevice, st);
            cudaEventRecord(br.stage_ev[slot], st);
        };
        bool ok0 = false, ok1 = false;
        m_.tp_worker().run_pair(
            [&] { stage_rank(0, b, stream_); ok0 = cudaGetLastError() == cudaSuccess; },
            [&] { stage_rank(1, b1, r1_.stream); ok1 = cudaGetLastError() == cudaSuccess; });
        if (!ok0 || !ok1) { err = "tensor-mode batch stage failed"; return false; }
        return true;
    }
    adapted_ = adapter_ >= 0;   // a batch's rows are all the base model's or all adapters'
    // keys_of rounds up to a power of two capped at context. Only this bucket changes the indexer's grid and pitch.
    key.insert(key.end(), {(uint64_t) v.n, (uint64_t) batch_keys_, m_.experts()->off_card()});
    append_batch_graph_key(key, any_head_, m_.experts()->all_on_card(), adapted_);
    const int slot = (int) (b.stage_n++ % kStage);
    core::window_sync::host_sync(b.stage_ev[slot]);
    int32_t* io = b.io_h + batch_io_slot_offset(slot, b.w.R);
    std::fill(io, io + 2 * b.w.R, 0);
    std::copy(v.w.tokens.begin(), v.w.tokens.end(), io);
    std::copy(v.w.positions.begin(), v.w.positions.end(), io + b.w.R);
    for (const Seg& sg : segs_)
        if (adapted_) std::fill_n(io + 2 * b.w.R + sg.row0, sg.rows, sg.s->adapter_);
    cudaMemcpyAsync(b.w.io, io, (size_t) (adapted_ ? 3 : 2) * b.w.R * 4, cudaMemcpyHostToDevice, stream_);
    stage_row_kv(slot, false);
    cudaEventRecord(b.stage_ev[slot], stream_);
    return check(err);
}

// The row tables of the segments (staging `slot`): every sparse attention layer's cache of each row, and with `mtp` the
// MTP block's.
void Session::stage_row_kv(int slot, bool mtp) {
    BatchScratch& b = m_.batch();
    const int layers = g_.sdsa_layers(), L = 2 * layers + 1, TL = layers + 1;
    const bool tail = m_.kv_host_vmm();
    uint8_t** h = b.row_kv_h + (size_t) slot * L * kBatchCap;
    const size_t tslot_off = (size_t) slot * TL * kBatchCap;
    const uint8_t** td_h = tail ? b.row_tail_data_h + tslot_off : nullptr;
    int32_t** tt_h = tail ? b.row_tail_tags_h + tslot_off : nullptr;
    for (const Seg& sg : segs_)
        for (int r = sg.row0; r < sg.row0 + sg.rows; ++r) {
            if (mtp) {
                const SdsaCache& sc = sg.s->mtp_cache_;
                h[(size_t) (L - 1) * kBatchCap + r] = sc.kv;
                if (tail) {
                    const size_t tidx = (size_t) layers * kBatchCap + r;
                    td_h[tidx] = sc.tail_data;
                    tt_h[tidx] = sc.tail_tags;
                }
            } else {
                for (int l = 0; l < layers; ++l) {
                    const SdsaCache& c = sg.s->caches_[(size_t) l];
                    h[(size_t) (2 * l) * kBatchCap + r] = c.kv;
                    h[(size_t) (2 * l + 1) * kBatchCap + r] = c.idx;
                    if (tail) {
                        const size_t tidx = (size_t) l * kBatchCap + r;
                        td_h[tidx] = c.tail_data;
                        tt_h[tidx] = c.tail_tags;
                    }
                }
            }
        }
    const size_t first = mtp ? (size_t) (L - 1) * kBatchCap : 0, n = mtp ? kBatchCap : (size_t) (L - 1) * kBatchCap;
    cudaMemcpyAsync(b.row_kv + first, h + first, n * sizeof(void*), cudaMemcpyHostToDevice, stream_);
    if (tail) {
        const size_t tfirst = mtp ? (size_t) layers * kBatchCap : 0, tn = mtp ? kBatchCap : (size_t) layers * kBatchCap;
        cudaMemcpyAsync(b.row_tail_data + tfirst, td_h + tfirst, tn * sizeof(void*), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(b.row_tail_tags + tfirst, tt_h + tfirst, tn * sizeof(void*), cudaMemcpyHostToDevice, stream_);
    }
    if (mtp) return;
    GdpSeg* gs = b.gseg_h + (size_t) slot * basalt::kernels::kWindowSegsMax;
    uint8_t* seg_of = b.seg_of_h + (size_t) slot * kBatchCap;
    float** tap_row = b.tap_row_h + (size_t) slot * kBatchCap;
    int end = 0;
    for (size_t i = 0; i < segs_.size(); ++i) {
        const Session& t = *segs_[i].s;
        // a one-row segment cannot be rolled back (the next call keeps its row), so its scan updates the kept state in place
        gs[i] = GdpSeg{t.gconv_, t.rec_in_, t.rec_conv_, t.rec_ab_, t.gs_, segs_[i].rows == 1 ? t.gs_ : t.gs_win_, segs_[i].row0,
                       segs_[i].rows};
        for (int r = 0; r < segs_[i].rows; ++r) {
            const int wr = segs_[i].row0 + r;
            seg_of[wr] = (uint8_t) i;
            tap_row[wr] = t.tap_ + (size_t) r * g_.n_embd;
        }
        end = std::max(end, segs_[i].row0 + segs_[i].rows);
    }
    cudaMemcpyAsync(b.gseg, gs, segs_.size() * sizeof(GdpSeg), cudaMemcpyHostToDevice, stream_);
    if (end > 0) {
        cudaMemcpyAsync(b.seg_of, seg_of, (size_t) end, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(b.tap_row, tap_row, (size_t) end * sizeof(float*), cudaMemcpyHostToDevice, stream_);
    }
}

// On the leader: every row through the blocks (launches only), each segment's state its own session's.
bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    if (m_.tp2()) {
        bool ok0 = false, ok1 = false;
        std::string e0, e1;
        auto run_rank = [&](int rank, std::string& er) -> bool {
            const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
            Work& w = m_.batch(rank).w;
            if (!m_.tp_gate().arrive(rank)) { er = "tensor-mode batch launch gate aborted"; return false; }
            try {
                const bk::PdlScope pdl(true, true);
                embed_streams(m_.embedding(), w.io, v.w.rows, g_.n_embd, w.streams, st);
                body_tp2(rank, w, v.w.rows, any_head_ ? v.w.rows : 0, 0, true);
            } catch (const std::exception& e) {
                m_.tp_abort_all();
                er = e.what();
                return false;
            }
            if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
                m_.tp_abort_all();
                er = std::string("CUDA: ") + cudaGetErrorString(ce);
                return false;
            }
            return true;
        };
        m_.tp_worker().run_pair([&] { ok0 = run_rank(0, e0); }, [&] { ok1 = run_rank(1, e1); });
        if (!ok0 || !ok1) {
            m_.tp_recover_or_exit(2000);
            err = !ok0 ? e0 : e1;
            return false;
        }
        m_.tp_experts()->issue_copies(m_.tp_worker());
        m_.tp_experts()->end_window_r0(v.w.rows, stream_);
        return true;
    }
    Work& w = m_.batch().w;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        embed_streams(m_.embedding(), w.io, v.w.rows, g_.n_embd, w.streams, stream_);
        body(w, v.w.rows, any_head_ ? v.w.rows : 0, batch_keys_, true);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return check(err);
}

// Session i's rows back: its head rows' logits, its window's record (settled by its next call), its history.
void Session::batch_take(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    if (i == 0 && !m_.tp2()) {   // the leader: the experts' copies behind the window, its choices to the host for the next one
        m_.experts()->issue_copies();
        m_.experts()->end_window(v.w.rows, v.stream);
    }
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    win_pos_ = r.pos;
    win_rows_ = sg.rows;
    win_inplace_ = sg.rows == 1;
    win_conv_inplace_ = sg.rows == 1;
    win_row0_ = sg.row0;
    win_seq_ = m_.tp2() ? m_.tp_experts()->last_window_seq() : 0;
    win_tok_.assign(r.tokens, r.tokens + r.n_tokens);
    const int h = v.head[i];
    head_rows_ = h;
    head_exact_ = true;
    batch_logits_ = nullptr;
    if (m_.tp2()) {
        head_full_ = true;
        last_tp_greedy_ = false;
    }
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
    const size_t cs_bytes = (size_t) bs.w.R * g_.n_embd * sizeof(float);
    const bool compact = total > kCompactBatchMinRows && !(shared.greedy || shared.temperature <= 0.0f) &&
                         bk::try_sample_compact(logits, total, g_.n_vocab, shared, bs.picks, bs.w.xa, cs_bytes, v.stream);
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
    if (m_.tp2()) {
        bool s1 = false;
        m_.tp_worker().run([&] { s1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess; });
        ok = ok && s1 && !m_.tp_timed_out_any();
        if (!ok) m_.tp_recover_or_exit(2000);
    }
    std::string err;
    if (ok && (m_.tp2() ? m_.tp_experts()->failed(err) : m_.experts()->failed(err))) ok = false;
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
