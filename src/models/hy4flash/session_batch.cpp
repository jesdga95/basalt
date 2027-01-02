// src/models/hy4flash/session_batch.cpp - Session hooks for the batch driver.
#include "models/hy4flash/session_internal.hpp"

namespace basalt::models::hy4flash {

bool Session::batch_stage0_capable() const {
    return split_ && m_.card_device(0) != m_.card_device(1) && active_state_ && !big_.rows && !cs_[1].big.rows &&
           (int64_t) hist_.size() + kMaxWindow <= backed_;
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    const core::OnDevice on(m_.device());
    struct EndCall { Session& s; ~EndCall() { s.set_card(0); } } end_call{*this};   // the engine is served from card 0
    release_prompt();
    if (!ensure_slot_active(err)) return false;
    if (r.pos > (int64_t) hist_.size()) {
        err = "position " + std::to_string(r.pos) + " does not follow the state's " + std::to_string(hist_.size());
        return false;
    }
    return ensure_positions(r.pos + r.n_tokens, err);
}

bool Session::batch_reserve_stage0(const model::DecodeRequest& r, std::string& err) {
    if (!active_state_ || big_.rows || cs_[1].big.rows) {
        err = "hy4flash: session not ready for split pipeline stage 0";
        return false;
    }
    if (r.pos > (int64_t) hist_.size()) {
        err = "position " + std::to_string(r.pos) + " does not follow the state's " + std::to_string(hist_.size());
        return false;
    }
    if (r.pos + r.n_tokens > backed_) {
        err = "hy4flash: position exceeds backed cache in stage 0";
        return false;
    }
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string& err) {
    for (const int32_t t : v.w.tokens)
        if (t < 0 || t >= g_.n_vocab) {
            err = "token " + std::to_string(t) + " is out of the vocabulary";
            return false;
        }
    batch_cells_.clear();
    for (int i = 0; i < v.n; ++i)
        batch_cells_.emplace_back(static_cast<Session*>(v.ss[i]), v.reqs[i].pos + v.reqs[i].n_tokens);
    return true;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    const core::OnDevice on(m_.device());
    if (!use_wide(v.w.rows, err)) return false;
    bsegs_.clear();
    for (int i = 0; i < v.n; ++i) {
        Session* s = static_cast<Session*>(v.ss[i]);
        const model::DecodeRequest& r = v.reqs[i];
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        bsegs_.push_back({s, sg.row0, sg.rows, r.pos, v.head[i]});
        if (!s->place_rope(r.pos, r.n_tokens, err)) return false;
        s->cells_valid_ = std::min(s->cells_valid_, r.pos);
        s->hist_.resize((size_t) r.pos);   // a position before the end drops the rows after it
        s->hist_.insert(s->hist_.end(), r.tokens, r.tokens + r.n_tokens);
        ToCard hc(*s, s->m_.head_card());   // the drafter queues on the head card
        s->dfly_.begin_window(r.pos);   // DFLY HOOK
        s->dfly_.run(0);
    }
    struct Lossy {
        Session& s;
        ~Lossy() { s.lossy_ = nullptr; if (s.split_) s.cs_[1].lossy = nullptr; }
    } lossy{*this};
    lossy_ = tier_ && tier_->route_lossy() ? tier_.get() : nullptr;
    if (split_)
        cs_[1].lossy = cs_[1].tier && cs_[1].tier->route_lossy() ? cs_[1].tier.get() : nullptr;
    const bool ad = m_.adapters() != nullptr &&
                    std::any_of(bsegs_.begin(), bsegs_.end(), [](const Seg& sg) { return sg.s->adapter_ >= 0; });
    graphs_ = !ad && use_graphs_;
    const bool ok = run_rows(v.w.tokens.data(), v.w.rows, v.reqs[0].pos, v.w.rows, err);
    graphs_ = false;
    // run_rows leaves the leader on the head card, where the head, logits and drafter live: every drafter's
    // last launch there must be queued while that card is current, on the batch's (head-card) stream.
    {
        ToCard hc(*this, m_.head_card());
        for (const Seg& sg : bsegs_) sg.s->dfly_.run(-1);   // DFLY HOOK
    }
    bsegs_.clear();
    return ok;
}

bool Session::batch_forward_stage0(const model::BatchView& v, std::string& err) {
    const core::OnDevice on(m_.card_device(0));
    set_card(0);
    if (!use_wide(v.w.rows, err)) return false;
    bsegs_.clear();
    for (int i = 0; i < v.n; ++i) {
        Session* s = static_cast<Session*>(v.ss[i]);
        const model::DecodeRequest& r = v.reqs[i];
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        bsegs_.push_back({s, sg.row0, sg.rows, r.pos, v.head[i]});
        if (!s->place_rope(r.pos, r.n_tokens, err)) return false;
        s->cells_valid_ = std::min(s->cells_valid_, r.pos);
        s->hist_.resize((size_t) r.pos);
        s->hist_.insert(s->hist_.end(), r.tokens, r.tokens + r.n_tokens);
    }
    lossy_ = tier_ && tier_->route_lossy() ? tier_.get() : nullptr;
    const bool ad = m_.adapters() != nullptr &&
                    std::any_of(bsegs_.begin(), bsegs_.end(), [](const Seg& sg) { return sg.s->adapter_ >= 0; });
    graphs_ = !ad && use_graphs_;
    const bool ok = run_body_stage0(v.w.tokens.data(), v.w.rows, v.reqs[0].pos, err);
    lossy_ = nullptr;
    graphs_ = false;
    if (ok) {
        pipe_counted_ = true;
        for (int i = 0; i < v.n; ++i)
            static_cast<Session*>(v.ss[i])->turn_count(v.reqs[i].n_tokens);
    } else {
        pipe_counted_ = false;
        bsegs_.clear();
        cudaStreamSynchronize(stream_);
    }
    return ok;
}

bool Session::batch_forward_stage1(const model::BatchView& v, std::string& err) {
    const core::OnDevice on(m_.card_device(m_.head_card()));
    set_card(m_.head_card());
    for (int i = 0; i < v.n; ++i) {
        Session* s = static_cast<Session*>(v.ss[i]);
        const model::DecodeRequest& r = v.reqs[i];
        s->dfly_.begin_window(r.pos);   // DFLY HOOK (host state; tap copies run on head card)
        s->dfly_.run(0);
    }
    struct Lossy {
        Session& s;
        ~Lossy() { s.lossy_ = nullptr; }
    } lossy{*this};
    lossy_ = tier_ && tier_->route_lossy() ? tier_.get() : nullptr;
    const bool ad = m_.adapters() != nullptr &&
                    std::any_of(bsegs_.begin(), bsegs_.end(), [](const Seg& sg) { return sg.s->adapter_ >= 0; });
    graphs_ = !ad && use_graphs_;
    const bool ok = run_body_stage1(v.w.tokens.data(), v.w.rows, v.reqs[0].pos, v.w.rows, err);
    graphs_ = false;
    if (ok) {
        for (const Seg& sg : bsegs_) sg.s->dfly_.run(-1);   // DFLY HOOK on head card
    } else {
        cudaStreamSynchronize(stream_);
    }
    bsegs_.clear();
    return ok;
}

void Session::batch_take(const model::BatchView& v, int i) {
    const core::OnDevice on(m_.card_device(m_.head_card()));
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const Session* lead = static_cast<const Session*>(v.ss[0]);
    const int h = v.head[i];
    const size_t V = (size_t) g_.n_vocab;
    if (!lead->pipe_counted_) turn_count(r.n_tokens);
    last_rows_ = h;
    if (h == 0) return;
    // logits_ is the head card's product (cs_[head] in a split): queue the copies there, on the batch's stream,
    // and restore the card the engine is served from on exit.
    ToCard hc(*this, m_.head_card());
    // The leader's logits live in the head card's CardState; they are in tier_/logits_ only while that card is
    // active. Resolve the pointer the same way set_card would, without swapping the leader's run state here.
    const float* src = lead->bt_logits_ + (size_t) (sg.row0 + sg.rows - h) * V;   // the head card's rows the batch's head wrote
    // the leader's own rows first: its copy lands below every later segment's rows
    if (src != logits_) cudaMemcpyAsync(logits_, src, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, V * 4, cudaMemcpyDeviceToHost, v.stream);
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    const core::OnDevice on(m_.card_device(m_.head_card()));
    ToCard hc(*this, m_.head_card());   // pick_ and the sampler's history live with the head card's logits
    if (!draw(v.reqs[i], 0, v.head[i], v.stream, err)) return nullptr;
    cudaMemcpyAsync(pick_h_, pick_, (size_t) v.head[i] * 4, cudaMemcpyDeviceToHost, v.stream);
    return pick_h_;
}

// run_rows leaves the leader on the head card, while a take/draw's ToCard restores the CUDA device to card 0.
// End every batch (successful or early) with card_ and the current device back on card 0: the engine is served
// from there and the next call on this session must not start with a stale card_/device pair.
bool Session::batch_end(std::optional<cudaError_t> synced) {
    if (synced == cudaSuccess)
        for (const auto& [session, end] : batch_cells_) session->cells_valid_ = end;
    batch_cells_.clear();
    pipe_counted_ = false;
    bsegs_.clear();
    if (wide_bufs_) {   // back on the session's own window buffers, on each card
        wide_bufs_ = false;
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            set_card(c);
            if (!big_.rows && sc_) use(sc_->dec);
        }
    }
    graphs_ = false;
    adapted_ = false;
    lossy_ = nullptr;
    if (split_) cs_[1].lossy = nullptr;
    set_card(0);
    if (cudaSetDevice(m_.card_device(0)) != cudaSuccess) return false;
    return synced == cudaSuccess;
}

}  // namespace basalt::models::hy4flash
