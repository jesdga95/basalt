// src/models/hy4flash/session_run.cpp - Session row runs: the join body, run_rows and run_body, the layer ranges and stages, the hand-off, positions and the rope table.
#include "models/hy4flash/session_internal.hpp"
#include "basalt/platform/memory.hpp"

namespace basalt::models::hy4flash {

bool Session::join_body(std::string& err) {
    Pending& pd = pend_;
    core::ExpertTier& tier = pd.tier ? *pd.tier : *tier_;   // the dispatch's tier and stream (see Pending)
    cudaStream_t st = pd.stream ? pd.stream : stream_;
    bool ok = true;
    if (pd.cpu) tier.finish_cpu();
    if (pd.reading) {
        if (tier.await_reads(err)) {
            tier.start_cpu_rows(pd.tl, h_x_, pd.lk, pd.start, pd.tok, pd.row, h_rows_, /*reading=*/true);
            tier.finish_cpu();
        } else {
            ok = false;
        }
        tier.promote(pd.tl, pd.lk);
    }
    std::string pe;
    if (pd.peer && pd.peer_raised && !pd.peer->finish(nullptr, pe)) ok = false;
    if (pd.peer && !pd.peer_raised) pd.peer->raise(0, nullptr, nullptr, pe);
    if (!pe.empty() && err.empty()) err = pe;
    if (pd.word) {
        std::atomic_thread_fence(std::memory_order_release);   // the rows before the word
        *(volatile uint32_t*) ((pd.words ? pd.words : h_words_) + 1) = pd.word;
    }
    if (pd.reading) tier.mark_gap(st);
    return ok;
}

// R rows at pos0..: the whole forward; the logits of the last `head_rows` rows go to logits_. The chunk starts on
// card 0 and, with a split, ends on the head card: its work is queued last and the caller samples there.
bool Session::run_rows(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err) {
    set_card(0);
    bool ok = run_rows_impl(tokens, R, pos0, head_rows, err);
    if (!join_moe(err)) ok = false;
    if (!ok) {   // a failed call must leave no kernel running on either card
        core::window_sync::host_sync(stream_);
        if (split_) cudaStreamSynchronize(cs_[(size_t) (card_ == 0 ? 1 : 0)].stream);
    }
    return ok;
}

bool Session::run_rows_impl(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err) {
    if (!bsegs_.empty()) return run_body(tokens, R, pos0, head_rows, err);   // a batch: each session checked and placed its rows
    if (pos0 + R > m_.context()) {
        err = "position " + std::to_string(pos0 + R - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    for (int t = 0; t < R; ++t)
        if ((tokens[t] < 0 && !emb_rows_) || tokens[t] >= g_.n_vocab) {   // [vision] -1: an embedding row
            err = "token " + std::to_string(tokens[t]) + " is out of the vocabulary";
            return false;
        }
    if (pos0 > (int64_t) hist_.size()) {
        err = "position " + std::to_string(pos0) + " does not follow the state's " + std::to_string(hist_.size());
        return false;
    }
    if (!ensure_positions(pos0 + R, err)) return false;   // before anything changes: a refusal leaves the state as it was
    cells_valid_ = std::min(cells_valid_, pos0);
    hist_.resize((size_t) pos0);   // a position before the end drops the rows after it
    hist_.insert(hist_.end(), tokens, tokens + R);
    place_rope(pos0, R);   // [vision]
    return run_body(tokens, R, pos0, head_rows, err);
}

bool Session::run_body(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err) {
    if (tier_) tier_->begin_token(bsegs_.empty() ? std::min(R, kMaxWindow) : R);
    if (lossy_) lossy_->publish_held(stream_);   // ahead of the rows' first router
    if (!bsegs_.empty()) stage_batch_adapters(R);
    else adapted_ = m_.adapters() != nullptr && adapter_ >= 0;
    struct Drain {
        Session* s;
        ~Drain() { s->drain_prefetch(); }
    } drain{this};
    if (bsegs_.empty()) prefetch_engram(pos0, R);
    const int E = g_.n_embd;
    bk::HcPlainArgs hc;
    hc.n_embd = E;
    hc.rms_eps = g_.rms_eps;
    hc.hc_eps = g_.hc_eps;
    hc.magnitude = g_.hc_magnitude;
    for (int t = 0; t < R; ++t)
        if (emb_rows_) {   // [vision] an image row stands in for the token's embedding
            std::memcpy(h_e_ + (size_t) t * E, emb_rows_ + (size_t) t * E, (size_t) E * 4);
        } else if (!m_.embedding_row(tokens[t], h_e_ + (size_t) t * E)) {
            err = "no embedding row";
            return false;
        }
    put_f32(e_, h_e_, d_e_, (int64_t) R * E);
    if (graphs_) {   // the window's first position, for the graphs' row spans (sliding-window layers)
        *pos_h_ = (int32_t) pos0;
        cudaMemcpyAsync(pos_d_, pos_h_, 4, cudaMemcpyHostToDevice, stream_);
    }
    fill_streams(e_, E, R, X_, stream_);
    if (!m_.diag_dump().empty()) dump("hc_init", X_, (int64_t) R * 4 * E);
    ring_wait_idle();
    ring_layer_[0] = ring_layer_[1] = -1;
    const bool prefill = big_.rows != 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (prefill) {
            core::progress_at("hy4flash prefill: layer", l, pos0);
            core::progress_beat();
        }
        if (split_ && l == cut_ && !hand_off(R, pos0, err)) return false;   // the layers from here run on card 1
        ring_ahead(l, R);
        if (!engram(l, pos0, R, tokens, err)) return false;
        if (diag(l) && !g_.swa.empty() && l >= 1) dump("engram_out-" + std::to_string(l), X_, (int64_t) R * 4 * E);
        if (graphs_ && l >= g_.n_dense) {
            if (!(bsegs_.empty() ? layer_replayed(l, pos0, R, hc, err) : layer_batched(l, pos0, R, hc, err))) return false;
            continue;
        }
        bk::hc_mixes_plain(X_, F(l, "hc_attn_fn.weight"), F(l, "hc_attn_scale.weight"), F(l, "hc_attn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
        bk::hc_pre_rms_norm(X_, coef_, bk::kHcCoef, F(l, "attn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
        if (diag(l)) dump("attn_norm-" + std::to_string(l), xn_, (int64_t) R * E);
        const bool fuse_hc = m_.diag_dump().empty() && E == 3072;
        const double ta = now_ms();
        if (!attention(l, pos0, R, err, fuse_hc)) return false;
        t_att_ms_ += now_ms() - ta;
        if (!fuse_hc) bk::hc_post(attn_, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
        std::swap(X_, Xn_);
        if (diag(l)) dump("hc_attn_out-" + std::to_string(l), X_, (int64_t) R * 4 * E);
        bk::hc_mixes_plain(X_, F(l, "hc_ffn_fn.weight"), F(l, "hc_ffn_scale.weight"), F(l, "hc_ffn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
        bk::hc_pre_rms_norm(X_, coef_, bk::kHcCoef, F(l, "ffn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
        if (diag(l)) dump("ffn_norm-" + std::to_string(l), xn_, (int64_t) R * E);
        const double tf = now_ms();
        if (!ffn(l, R, err, fuse_hc)) return false;
        t_ffn_ms_ += now_ms() - tf;
        if (fuse_hc) {
            if (l < g_.n_dense)
                add_norm_hc_post(mlp_, nullptr, F(l, "post_ffw_norm.weight"), g_.rms_eps, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
            else
                add_norm_hc_post(moe_out_, sh_, F(l, "post_ffw_norm.weight"), g_.rms_eps, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
        } else {
            bk::rms_norm_rows(mlp_, F(l, "post_ffw_norm.weight"), mlp2_, R, E, g_.rms_eps, stream_);
            if (diag(l)) dump("ffn_out-" + std::to_string(l), mlp2_, (int64_t) R * E);
            bk::hc_post(mlp2_, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
        }
        std::swap(X_, Xn_);
        adapt_stream(l, X_, R);
        if (!m_.diag_dump().empty()) dump("l_out-" + std::to_string(l), X_, (int64_t) R * 4 * E);
        if (prefill_live_ && *prefill_live_ && l + 1 < g_.n_layers)
            (*prefill_live_)(prefill_t0_ + (int) ((int64_t) prefill_n_ * (l + 1) / g_.n_layers));
    }
    if (!join_moe(err)) return false;
    if (tier_) tier_->pump(-1, core::ExpertTier::kAllPieces);
    if (head_rows > 0) {
        const float* x = X_ + (size_t) (R - head_rows) * 4 * E;
        bk::hc_mixes_plain(x, (const float*) m_.tensor("output_hc_fn.weight")->ptr, (const float*) m_.tensor("output_hc_scale.weight")->ptr,
                           (const float*) m_.tensor("output_hc_base.weight")->ptr, head_rows, 4, hc, hcws_, coef_, stream_);
        bk::hc_pre(x, coef_, bk::hc_plain_coef_stride(4), head_rows, E, cur_, stream_);
        float* fin = wide_bufs_ ? sc_->wide_fin : fin_;   // a wide batch's head rows: the card's wide buffers
        bt_logits_ = wide_bufs_ ? sc_->wide_logits : logits_;
        bk::rms_norm_rows(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, fin, head_rows, E, g_.rms_eps, stream_);
        if (bsegs_.empty()) dfly_.hidden(R - head_rows, head_rows, fin, stream_);   // DFLY HOOK
        else   // a batch's head runs every row: each conversation's drafter its segment's head rows
            for (const Seg& sg : bsegs_)
                sg.s->dfly_.hidden(sg.rows - sg.head, sg.head, fin + (size_t) (sg.row0 + sg.rows - sg.head) * E, stream_);
        const DevTensor* head = m_.tensor("output.weight");
        gemm(head, fin, bt_logits_, E, g_.n_vocab, head_rows);
        if (!m_.diag_dump().empty()) {
            dump("result_norm", fin, (int64_t) head_rows * E);
            dump("result_output", bt_logits_, (int64_t) head_rows * g_.n_vocab);
        }
        last_rows_ = head_rows;
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

// Runs layers [l_lo, l_hi) of a batched decode window on the currently active card (used by both stage 0 and stage 1).
bool Session::run_layers_range(const int32_t* tokens, int R, int64_t pos0, int l_lo, int l_hi, std::string& err) {
    const int E = g_.n_embd;
    bk::HcPlainArgs hc;
    hc.n_embd = E;
    hc.rms_eps = g_.rms_eps;
    hc.hc_eps = g_.hc_eps;
    hc.magnitude = g_.hc_magnitude;
    for (int l = l_lo; l < l_hi; ++l) {
        ring_ahead(l, R);
        if (!engram(l, pos0, R, tokens, err)) return false;
        if (graphs_ && l >= g_.n_dense) {
            if (!layer_batched(l, pos0, R, hc, err)) return false;
            continue;
        }
        bk::hc_mixes_plain(X_, F(l, "hc_attn_fn.weight"), F(l, "hc_attn_scale.weight"), F(l, "hc_attn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
        bk::hc_pre_rms_norm(X_, coef_, bk::kHcCoef, F(l, "attn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
        const bool fuse_hc = E == 3072;
        const double ta = now_ms();
        if (!attention(l, pos0, R, err, fuse_hc)) return false;
        t_att_ms_ += now_ms() - ta;
        if (!fuse_hc) bk::hc_post(attn_, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
        std::swap(X_, Xn_);
        bk::hc_mixes_plain(X_, F(l, "hc_ffn_fn.weight"), F(l, "hc_ffn_scale.weight"), F(l, "hc_ffn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
        bk::hc_pre_rms_norm(X_, coef_, bk::kHcCoef, F(l, "ffn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
        const double tf = now_ms();
        if (!ffn(l, R, err, fuse_hc)) return false;
        t_ffn_ms_ += now_ms() - tf;
        if (fuse_hc) {
            if (l < g_.n_dense)
                add_norm_hc_post(mlp_, nullptr, F(l, "post_ffw_norm.weight"), g_.rms_eps, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
            else
                add_norm_hc_post(moe_out_, sh_, F(l, "post_ffw_norm.weight"), g_.rms_eps, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
        } else {
            bk::rms_norm_rows(mlp_, F(l, "post_ffw_norm.weight"), mlp2_, R, E, g_.rms_eps, stream_);
            bk::hc_post(mlp2_, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
        }
        std::swap(X_, Xn_);
        adapt_stream(l, X_, R);
    }
    return true;
}

// Split-pipeline stage 0 (card 0 only): embeddings, layers [0, cut_), hand_off_out, card-0 tier pump.
bool Session::run_body_stage0(const int32_t* tokens, int R, int64_t pos0, std::string& err) {
    if (tier_) tier_->begin_token(R);
    if (lossy_) lossy_->publish_held(stream_);
    if (!bsegs_.empty()) stage_batch_adapters(R);
    const int E = g_.n_embd;
    for (int t = 0; t < R; ++t)
        if (!m_.embedding_row(tokens[t], h_e_ + (size_t) t * E)) {
            err = "no embedding row";
            return false;
        }
    put_f32(e_, h_e_, d_e_, (int64_t) R * E);
    if (graphs_) {
        *pos_h_ = (int32_t) pos0;
        cudaMemcpyAsync(pos_d_, pos_h_, 4, cudaMemcpyHostToDevice, stream_);
    }
    fill_streams(e_, E, R, X_, stream_);
    ring_wait_idle();
    ring_layer_[0] = ring_layer_[1] = -1;
    if (!run_layers_range(tokens, R, pos0, 0, cut_, err)) {
        (void) join_moe(err);
        return false;
    }
    if (!hand_off_out(R, err)) return false;
    if (tier_) tier_->pump(-1, core::ExpertTier::kAllPieces);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

// Split-pipeline stage 1 (card 1 only): hand_off_in, layers [cut_, L), head, dfly_.hidden, card-1 tier pump.
bool Session::run_body_stage1(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err) {
    if (!hand_off_in(R, pos0, err)) return false;
    if (!run_layers_range(tokens, R, pos0, cut_, g_.n_layers, err)) {
        (void) join_moe(err);
        return false;
    }
    if (!join_moe(err)) return false;
    if (tier_) tier_->pump(-1, core::ExpertTier::kAllPieces);
    if (head_rows > 0) {
        const int E = g_.n_embd;
        bk::HcPlainArgs hc;
        hc.n_embd = E;
        hc.rms_eps = g_.rms_eps;
        hc.hc_eps = g_.hc_eps;
        hc.magnitude = g_.hc_magnitude;
        const float* x = X_ + (size_t) (R - head_rows) * 4 * E;
        bk::hc_mixes_plain(x, (const float*) m_.tensor("output_hc_fn.weight")->ptr, (const float*) m_.tensor("output_hc_scale.weight")->ptr,
                           (const float*) m_.tensor("output_hc_base.weight")->ptr, head_rows, 4, hc, hcws_, coef_, stream_);
        bk::hc_pre(x, coef_, bk::hc_plain_coef_stride(4), head_rows, E, cur_, stream_);
        float* fin = wide_bufs_ ? sc_->wide_fin : fin_;
        bt_logits_ = wide_bufs_ ? sc_->wide_logits : logits_;
        bk::rms_norm_rows(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, fin, head_rows, E, g_.rms_eps, stream_);
        for (const Seg& sg : bsegs_)
            sg.s->dfly_.hidden(sg.rows - sg.head, sg.head, fin + (size_t) (sg.row0 + sg.rows - sg.head) * E, stream_);
        const DevTensor* head = m_.tensor("output.weight");
        gemm(head, fin, bt_logits_, E, g_.n_vocab, head_rows);
        last_rows_ = head_rows;
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

// Card-0 half of a split-pipeline hand-off (called with card 0 current): stages X_ into pinned hand_.h and drains card 0.
bool Session::hand_off_out(int R, std::string& err) {
    const int64_t floats = (int64_t) R * 4 * g_.n_embd;
    if (hand_.floats < floats) {
        {   // the previous chunk's copy-in may still be reading the old slots on the head card's stream: drain it
            // before freeing pinned memory a stream can still touch
            const core::OnDevice on(m_.card_device(m_.head_card()));
            (void) cudaStreamSynchronize(cs_[(size_t) m_.head_card()].stream);
        }
        if (hand_.h[0]) cudaFreeHost(hand_.h[0]);
        if (hand_.h[1]) cudaFreeHost(hand_.h[1]);
        hand_.h[0] = hand_.h[1] = nullptr;
        hand_.floats = 0;
        void* p = nullptr;
        if (cudaMallocHost(&p, (size_t) floats * 4) != cudaSuccess) {
            (void) cudaGetLastError();   // drain the sticky error so a later check does not see a stale one
            err = "no pinned room for the hand-off";
            return false;
        }
        hand_.h[0] = (float*) p;
        if (cudaMallocHost(&p, (size_t) floats * 4) != cudaSuccess) {
            (void) cudaGetLastError();   // drain the sticky error so a later check does not see a stale one
            err = "no pinned room for the hand-off";
            return false;
        }
        hand_.h[1] = (float*) p;
        hand_.floats = floats;
    }
    float* const slot = hand_.h[hand_.slot];
    hand_.last = slot;
    hand_.slot ^= 1;
    const bool copy_out = cudaMemcpyAsync(slot, X_, (size_t) floats * 4, cudaMemcpyDeviceToHost, stream_) == cudaSuccess;
    if (!join_moe(err)) return false;
    ring_join();
    if (ra_st_) cudaStreamSynchronize(ra_st_);
    if (!copy_out || cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the hand-off out failed";
        return false;
    }
    return true;
}

// Card-1 half of a split-pipeline hand-off (called with card 1 current): pulls card 0's pinned hand_.last onto card 1.
bool Session::hand_off_in(int R, int64_t pos0, std::string& err) {
    const int64_t floats = (int64_t) R * 4 * g_.n_embd;
    if (tier_) tier_->begin_token(R);
    if (lossy_) lossy_->publish_held(stream_);
    if (!bsegs_.empty()) stage_batch_adapters(R);
    if (graphs_) {
        *pos_h_ = (int32_t) pos0;
        cudaMemcpyAsync(pos_d_, pos_h_, 4, cudaMemcpyHostToDevice, stream_);
    }
    ring_join();
    ring_layer_[0] = ring_layer_[1] = -1;
    if (cudaMemcpyAsync(X_, hand_.last, (size_t) floats * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "the hand-off in failed";
        return false;
    }
    return true;
}

// The cut between the cards: card 0's part of the chunk is done, and its X [R, 4E] travels to card 1 through pinned
// staging (a GeForce pair has no peer access; the copy goes over the host either way). Two slots alternate, so the next
// chunk's copy-out needs no wait for this one's copy-in, and card 0 stays free to run ahead of card 1's tail.
bool Session::hand_off(int R, int64_t pos0, std::string& err) {
    const int64_t floats = (int64_t) R * 4 * g_.n_embd;
    if (hand_.floats < floats) {
        {   // the previous chunk's copy-in may still be reading the old slots on the head card's stream: drain it
            // before freeing pinned memory a stream can still touch
            const core::OnDevice on(m_.card_device(m_.head_card()));
            (void) cudaStreamSynchronize(cs_[(size_t) m_.head_card()].stream);
        }
        if (hand_.h[0]) cudaFreeHost(hand_.h[0]);
        if (hand_.h[1]) cudaFreeHost(hand_.h[1]);
        hand_.h[0] = hand_.h[1] = nullptr;
        hand_.floats = 0;
        void* p = nullptr;
        if (cudaMallocHost(&p, (size_t) floats * 4) != cudaSuccess) {
            (void) cudaGetLastError();   // drain the sticky error so a later check does not see a stale one
            err = "no pinned room for the hand-off";
            return false;
        }
        hand_.h[0] = (float*) p;
        if (cudaMallocHost(&p, (size_t) floats * 4) != cudaSuccess) {
            (void) cudaGetLastError();   // drain the sticky error so a later check does not see a stale one
            err = "no pinned room for the hand-off";
            return false;
        }
        hand_.h[1] = (float*) p;
        hand_.floats = floats;
    }
    // the copy-out goes on card 0's stream behind its last kernel: no sync before it, and the host's joins run while
    // it crosses the bus - the one wait after it covers kernel, copy and joins alike
    float* const slot = hand_.h[hand_.slot];
    hand_.slot ^= 1;
    const bool copy_out = cudaMemcpyAsync(slot, X_, (size_t) floats * 4, cudaMemcpyDeviceToHost, stream_) == cudaSuccess;
    if (!join_moe(err)) return false;                    // card 0's last layer's MoE closes on its own card
    ring_join();                                         // its ring threads read card 0's tier: in before the swap
    if (ra_st_) cudaStreamSynchronize(ra_st_);           // ... and its read-ahead with it
    if (!copy_out || cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the hand-off out failed";
        return false;
    }
    set_card(1);
    // The pipeline boundary: card 1 may still run the previous chunk's part while card 0 has already run this one's.
    // Nothing below may touch what that part still reads - its tier slots (the claims here evict), its mapped stage,
    // the pinned staging re-written per chunk - so drain it here. With balanced cards it waits nothing: card 1 had
    // all of card 0's stage to finish; with a slow card 1 it waits the imbalance, which no queueing can hide.
    if (cudaStreamSynchronize(stream_) != cudaSuccess) { err = "the hand-off in failed"; return false; }
    if (tier_) tier_->begin_token(bsegs_.empty() ? std::min(R, kMaxWindow) : R);   // card 1's tier sees the chunk like card 0's
    if (lossy_) lossy_->publish_held(stream_);
    if (!bsegs_.empty()) stage_batch_adapters(R);
    if (graphs_) {   // the window's first position, for its graphs' row spans (sliding-window layers)
        *pos_h_ = (int32_t) pos0;
        cudaMemcpyAsync(pos_d_, pos_h_, 4, cudaMemcpyHostToDevice, stream_);
    }
    ring_join();
    ring_layer_[0] = ring_layer_[1] = -1;
    return cudaMemcpyAsync(X_, slot, (size_t) floats * 4, cudaMemcpyHostToDevice, stream_) == cudaSuccess;
}

bool Session::ensure_positions(int64_t positions, std::string& err) {
    ToCard on_exit(*this, card_);
    grow_failed_ = false;
    grow_host_pressure_ = false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    if (backed_ == 0 && m_.dfly()) pk_[(size_t) m_.head_card()].set_unmapped(m_.drafter_bytes());
    const int cards = split_ ? 2 : 1;
    if (m_.kv_host_vmm()) {
        uint64_t host_need = 0;
        for (int c = 0; c < cards; ++c) host_need += pk_[(size_t) c].host_growth(positions);
        if (host_need > 0) {
            bool known = false;
            const uint64_t avail = platform::ram_budget(&known, true);
            if (known && host_need > avail) {
                grow_failed_ = true;
                grow_host_pressure_ = true;
                err = "--kv-resident host: not enough pinned RAM to back " + std::to_string(positions) + " positions (" +
                      std::to_string(avail >> 20) + " MiB free, " + std::to_string(host_need >> 20) + " MiB needed)";
                return false;
            }
        }
    }
    {   // every card's pool backs it, or none is asked
        for (int c = 0; c < cards; ++c) {
            core::SharedKvPool& pool = m_.kv_pool(c);
            const uint64_t need = pk_[(size_t) c].growth(positions);
            const std::lock_guard<std::mutex> lk(pool.mu);
            if (need > pool.pool.free()) {
                grow_failed_ = true;
                err = "the KV pool has no room for " + std::to_string(positions) + " positions in this slot (card " + std::to_string(c) +
                      ": " + std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
                return false;
            }
        }
    }
    auto rollback_cards = [&](int upto) {
        for (int c0 = 0; c0 < upto; ++c0) {
            ToCard rc(*this, c0);
            pk_[(size_t) c0].trim(backed_, m_.kv_pool(c0));
        }
    };
    bool lent = false, lent_all = false;
    for (int attempt = 0; attempt < 4; ++attempt) {
        std::string e;
        bool ok = true;
        for (int c = 0; ok && c < cards; ++c) {
            ToCard lc(*this, c);   // a card's caches map on that card
            bool refused = false;
            ok = pk_[(size_t) c].back(positions, m_.kv_pool(c), stream_, refused, e, tier_ ? tier_->free_floor() : 256ull << 20);
            if (!ok && !pk_[(size_t) c].usable()) {   // a mapping that failed for another reason than the card's room
                rollback_cards(c);
                err = "the latent caches cannot be mapped: " + e;
                return false;
            }
            if (!ok && m_.kv_host_vmm() && pk_[(size_t) c].host_out_of_memory()) {
                rollback_cards(c);
                if (lent && !big_.rows) {
                    for (int c0 = 0; c0 < cards; ++c0) {
                        ToCard tc(*this, c0);
                        std::string r;
                        tier_->reclaim(r);
                    }
                }
                grow_failed_ = true;
                grow_host_pressure_ = true;
                err = "the latent caches cannot grow to " + std::to_string(positions) + " positions (host RAM full): " + e;
                return false;
            }
            if (!ok && pk_[(size_t) c].growth(positions) > m_.kv_pool(c).pool.free()) {   // the pool is short: refused
                rollback_cards(c);
                grow_failed_ = true;
                err = e;
                return false;
            }   // else the card is short of room: the tier makes it below
        }
        if (ok) {
            backed_ = positions;
            if (lent && !big_.rows) {   // lent here, outside a prompt (which takes its slots back at its end)
                for (int c = 0; c < cards; ++c) {
                    ToCard tc(*this, c);
                    std::string r;
                    if (!tier_->reclaim(r)) basalt::log::warn("basalt hy4flash", "the latent caches took expert slots on card %d at %lld positions: %s", c, (long long) positions, r.c_str());
                }
            }
            return true;
        }
        if (!tier_ || tier_->frozen() || attempt == 3 || lent_all) {
            if (lent && !big_.rows) {
                for (int c = 0; c < cards; ++c) {
                    ToCard tc(*this, c);
                    std::string r;
                    tier_->reclaim(r);
                }
            }
            err = "the latent caches cannot grow to " + std::to_string(positions) + " positions: " + e + "; a smaller --max-context leaves more for the expert tier";
            grow_failed_ = true;
            return false;
        }
        for (int c = 0; c < cards; ++c) {   // both cards make room, each out of its own tier
            set_card(c);
            core::window_sync::host_sync(stream_);   // inside a decode window the wait is the window's gpu_wait; elsewhere (prefill, restore, init) it is side time
            if (attempt == 0) {
                if (ring_) ring_close();
                tier_->shrink();
            } else if (attempt == 1 && tier_->partial_lend() && tier_->lend(pk_[(size_t) c].growth(positions))) {
                lent = true;
            } else {
                tier_->lend_all();
                lent = lent_all = true;
            }
        }
    }
    return false;
}

// [vision] The rotary positions of the R cells about to be filled (text, or the rows of the picture block being fed), kept per
// cell on the host and, once a picture is in the session, on the device where the kernels read them (MlaArgs::cell_rope).
void Session::sync_rope(int64_t pos) {
    rope_.rewind(pos);
    if (!rope_.has_image()) {
        rope_on_ = false;
        rope_uploaded_ = 0;
    } else if (rope_uploaded_ > pos) {
        rope_uploaded_ = pos;
    }
    while (rope_.size() < pos) rope_.push_text();   // cells the session never placed (a restored history) count as text
}

// The rotary position a text token at cell `pos` takes, the track left as it is (the drafter's block, before its window).
int64_t Session::text_rope(int64_t pos) const {
    const int64_t have = std::min<int64_t>(pos, rope_.size());
    return (have > 0 ? rope_.at(have - 1).last() + 1 : 0) + (pos - have);
}

void Session::place_rope(int64_t pos0, int R) {
    sync_rope(pos0);
    for (int t = 0; t < R; ++t) {
        if (emb_rows_) { rope_.push_row(img_start_, img_nx_, img_j_ + t); rope_on_ = true; }
        else rope_.push_text();
    }
    if (!rope_on_) return;
    for (int card = 0; card < (split_ ? 2 : 1); ++card) {   // the table is made with the session's first picture
        ToCard tc(*this, card);
        if (rope_dev_) continue;
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) m_.context() * 12) != cudaSuccess) {
            cudaGetLastError();
            basalt::log::warn("basalt hy4flash", "no device memory for the picture's rotary table: its rows read text positions");
            return;
        }
        bufs_.push_back(p);
        rope_dev_ = (int32_t*) p;
    }
    const int64_t from = std::min(pos0, rope_uploaded_);
    const size_t n3 = (size_t) (pos0 + R - from) * 3;
    if (!split_) {   // one card: the host table's own lifetime bounds the copy, as it always did
        std::vector<int32_t> tab;
        tab.reserve(n3);
        for (int64_t c = from; c < pos0 + R; ++c) tab.insert(tab.end(), {rope_.at(c).t, rope_.at(c).h, rope_.at(c).w});
        cudaMemcpyAsync(rope_dev_ + from * 3, tab.data(), n3 * 4, cudaMemcpyHostToDevice, stream_);
        core::window_sync::host_sync(stream_);   // the host table is a temporary
        rope_uploaded_ = pos0 + R;
        return;
    }
    // a split: the copy must not wait for a card whose part of the last chunk still runs (a pageable copy would), so
    // it goes from pinned staging both cards read. hand_off drains both cards before the next chunk re-writes it.
    if (rope_pin_n_ < n3) {
        cudaFreeHost(rope_pin_);
        rope_pin_ = nullptr;
        rope_pin_n_ = 0;
        if (cudaMallocHost((void**) &rope_pin_, n3 * 4) != cudaSuccess) {   // (the table stays stale: positions then read old rows)
            basalt::log::warn("basalt hy4flash", "the rope staging's pinned memory failed: %lld rows keep the old table",
                              (long long) (n3 / 3));
            return;
        }
        rope_pin_n_ = n3;
    }
    int32_t* p = rope_pin_;
    for (int64_t c = from; c < pos0 + R; ++c, p += 3) { *p = rope_.at(c).t; p[1] = rope_.at(c).h; p[2] = rope_.at(c).w; }
    for (int card = 0; card < 2; ++card) {   // both cards' kernels read their own table
        set_card(card);
        cudaMemcpyAsync(rope_dev_ + from * 3, rope_pin_, n3 * 4, cudaMemcpyHostToDevice, stream_);
    }
    set_card(0);
    rope_uploaded_ = pos0 + R;
}

}  // namespace basalt::models::hy4flash
