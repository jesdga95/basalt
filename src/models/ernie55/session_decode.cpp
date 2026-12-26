// src/models/ernie55/session_decode.cpp - ERNIE-5.5-Flash session: decode windows, the drafter's calls, prefill chunks and resampling.
#include "models/ernie55/session_internal.hpp"
#include "basalt/core/head_draws.hpp"

namespace basalt::models::ernie55 {

model::Result ErnieSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (!drafter_) return {model::Status::NotImplemented, "ernie55: no dspark drafter loaded"};
    EndCall end_call{*this};
    set_card(m_.head_card());   // the drafter runs beside the output head, on its stream and rows
    std::string err;
    if (!flush_features(pos, err)) return {model::Status::Error, err};
    drafter_->forget_from(dwin_, pos);
    const int lim = std::min(max_window() - 1, drafter_->block_size());
    if (lim < 1) {
        last_draft_ = {};
        draft_pending_ = false;
        return {};
    }
    const int want = std::clamp(n, 1, lim);
    if (!drafter_->draft_begin(dwin_, anchor, pos, want, stream_, err))
        return {model::Status::Error, err};
    draft_pending_ = true;
    return {};
}

model::Result ErnieSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    if (!drafter_) return {model::Status::NotImplemented, "ernie55: no dspark drafter loaded"};
    n = 0;
    if (!draft_pending_) return {};   // draft_begin declined to start one (no room in the window)
    draft_pending_ = false;
    std::string err;
    if (!drafter_->draft_end(last_draft_, need, err)) return {model::Status::Error, err};
    n = std::min(max_n, last_draft_.n);
    std::copy(last_draft_.token, last_draft_.token + n, ids);
    std::copy(last_draft_.conf, last_draft_.conf + n, conf);
    return {};
}

model::Result ErnieSession::decode_window(const model::DecodeRequest& r) {
    EndCall end_call{*this};
    set_card(0);
    if (big_.ready || (split_ && cs_[(size_t) 1].big.ready)) release_prompt();
    if (r.n_tokens <= 0 || r.n_tokens > kMaxDecodeWindow)
        return {model::Status::Error, "ernie55: decode_window n_tokens out of range"};
    if (r.pos < 0 || r.pos + r.n_tokens > m_.context())
        return {model::Status::Refused, "ernie55: context limit reached"};
    std::string err;
    if (r.pos + r.n_tokens > backed_ && !ensure_positions(r.pos + r.n_tokens, err))
        return {grow_failed_ ? model::Status::Refused : model::Status::Error, "ernie55: " + err};
    if (drafter_) {
        if (r.pos == 0) {
            drafter_->reset(dwin_);   // the window's pending or held drafts go with the context
            draft_pending_ = false;
            feat_n_ = 0;
        } else {
            if (!flush_features(r.pos, err)) return {model::Status::Error, err};
            drafter_->forget_from(dwin_, r.pos);
        }
    }
    // every card's tier begins this window (its device current as the copies it queues land layer by layer); a
    // card without a tier keeps the plain expert path
    bool tiers = true;
    for (int c = 0; c < nc_; ++c) {
        ToCard there{*this, c};
        auto& st = m_.shared_tier(c);
        if (!d_x_ && st.h_x) {
            if (!ck(cudaHostGetDevicePointer((void**) &d_x_, st.h_x, 0), "h_x on the card", err) ||
                !ck(cudaHostGetDevicePointer((void**) &d_rows_, st.h_rows, 0), "h_rows on the card", err))
                return {model::Status::Error, err};
        }
        core::ExpertTier* tier = st.tier.get();
        tiers = tiers && tier != nullptr;
        if (!tier) continue;
        tier->begin_token(r.n_tokens);
    }
    cells_valid_ = std::min(cells_valid_, r.pos);
    bool fwd = stage_rows(r.tokens, r.pos, r.n_tokens, err);
    if (fwd)   // the lossy routing's held slots land on each card ahead of its first MoE layer
        for (int c = 0; c < nc_; ++c) {
            ToCard there{*this, c};
            if (auto* tier = m_.shared_tier(c).tier.get(); tier && tier->route_lossy())
                tier->publish_held(stream_);
        }
    if (fwd) {
        // the layers run as graphs of their own, with the host's expert placement between the two of a MoE
        // layer: one replay per part instead of thousands of launches, and the host is free while the cards run
        staged_ = true;
        dec_window_ = true;
        graphs_ = tiers;
        set_card(0);
        const int l1 = split_ ? cut_ : g_.n_layers;
        fwd = forward_part(r.tokens, r.pos, r.n_tokens, !split_, false, 0, l1, err);
        if (fwd && split_) {   // card 0's rows cross, then its head card runs the rest
            if ((fwd = hand_off(r.n_tokens, err))) {
                set_card(1);
                fwd = forward_part(r.tokens, r.pos, r.n_tokens, true, false, cut_, g_.n_layers, err);
                set_card(0);
            }
        }
        graphs_ = false;
        dec_window_ = false;
        staged_ = false;
    }
    // the last layer's host share lands and every card's promotions go out; a failed window leaves no kernel
    // running on either card, and no read ahead waiting for a word that will not come
    if (!join_moe(err)) fwd = false;
    for (int c = 0; c < nc_; ++c) {
        ToCard there{*this, c};
        if (auto* tier = m_.shared_tier(c).tier.get(); tier) tier->pump(-1, core::ExpertTier::kAllPieces);
        if (!fwd) {
            core::window_sync::host_sync(stream_);
            core::window_sync::host_sync(ra_stream_);
        }
    }
    if (!fwd) return {model::Status::Error, err};
    last_window_n_ = r.n_tokens;
    if (drafter_) {
        feat_pos0_ = r.pos;
        feat_n_ = r.n_tokens;
    }

    // Sample next token(s) on the head card, where the window's logits stand
    set_card(m_.head_card());
    sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!r.sampling) sampling_.greedy = true;
    sampling_.logit_bias = bias_on_ ? d_bias_ : nullptr;

    history_len_ = (r.history && r.history_len > 0) ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t elems = (size_t) r.n_tokens * (size_t) history_len_;
        if (!ensure_hist(elems, err)) return {model::Status::Error, err};
        if (!ck(cudaMemcpyAsync(d_hist_, r.history, elems * sizeof(int32_t), cudaMemcpyHostToDevice, stream_),
                "history copy", err))
            return {model::Status::Error, err};
    }
    kernels::sample_tokens(d_logits_, r.n_tokens, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_,
                           sampling_, d_picks_, stream_);
    std::vector<int32_t> picks((size_t) r.n_tokens);
    if (!ck(cudaMemcpyAsync(picks.data(), d_picks_, (size_t) r.n_tokens * sizeof(int32_t), cudaMemcpyDeviceToHost,
                            stream_),
            "picks copy", err))
        return {model::Status::Error, err};
    if (r.logits) {
        if (!ck(cudaMemcpyAsync(r.logits, d_logits_ + (size_t) (r.n_tokens - 1) * g_.n_vocab,
                                (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                "logits copy", err))
            return {model::Status::Error, err};
    }
    for (int c = 0; c < nc_; ++c) {   // the window's cards both stand still before the tier's bookkeeping
        ToCard there{*this, c};
        if (!ck(core::window_sync::host_sync_yield(stream_), "decode sync", err)) return {model::Status::Error, err};
    }
    if (r.next_token) *r.next_token = picks.back();
    if (r.row_tokens) std::memcpy(r.row_tokens, picks.data(), (size_t) r.n_tokens * sizeof(int32_t));
    cells_valid_ = r.pos + r.n_tokens;
    return {};
}

model::Result ErnieSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {};
    if (r.pos < 0 || r.pos + r.n_tokens > m_.context())
        return {model::Status::Refused, "ernie55: prefill exceeds context"};
    EndCall end_call{*this};
    set_card(0);
    for (int c = 0; c < nc_; ++c) {
        ToCard there{*this, c};
        if (auto* tier = m_.shared_tier(c).tier.get(); tier) tier->forget_use();
    }
    std::string err;
    if (prompt_rows_ == 0 && elastic()) {
        const int64_t need = std::min<int64_t>(m_.context(), r.pos + std::max(r.total_tokens, r.n_tokens));
        const int64_t keep = need <= kv_base() ? kv_base()
            : std::min<int64_t>(m_.context(), (need + kGrowPositions - 1) / kGrowPositions * kGrowPositions);
        if (backed_ > keep) trim_kv(keep);
        if (need > backed_) {
            const int64_t ceiling = kv_ceiling();
            if (ceiling >= 0 && need > ceiling) {
                const int64_t floor_slots = stride_ > 0 ? (int64_t) (prompt_floor_bytes() / stride_) : 0;
                return {model::Status::Refused,
                        "ernie55: elastic KV: " + std::to_string(need) +
                            " positions would take the expert tier below the " + std::to_string(floor_slots) +
                            " slots a prompt chunk needs (about " + std::to_string(ceiling) +
                            " fit; --kv fp8 halves a position's bytes)"};
            }
            if (!ensure_positions(need, err))
                return {grow_failed_ ? model::Status::Refused : model::Status::Error, "ernie55: " + err};
        }
    } else if (r.pos + r.n_tokens > backed_) {
        if (!ensure_positions(r.pos + r.n_tokens, err))
            return {grow_failed_ ? model::Status::Refused : model::Status::Error, "ernie55: " + err};
    }
    if (drafter_) {
        if (r.pos == 0) {
            drafter_->reset(dwin_);   // the window's pending or held drafts go with the context
            draft_pending_ = false;
            feat_n_ = 0;
        } else {
            if (!flush_features(r.pos, err)) return {model::Status::Error, err};
            drafter_->forget_from(dwin_, r.pos);
        }
    }

    const int total = r.total_tokens > 0 ? r.total_tokens : r.n_tokens;
    const bool want_mmq = total > kMaxDecodeWindow &&
                          (m_.has_stq_layers() ||
                           (prefill::mmq::built() && prefill::mmq::fits(kTypeMXFP4, 2 * g_.n_ff_exp) &&
                            prefill::mmq::fits(kTypeMXFP4, g_.n_latent)));
    if (want_mmq && prompt_rows_ == 0) {
        if (!open_prompt(total, err)) {
            basalt::log::warn("basalt ernie55", "prompt MMQ staging unavailable (%s); falling back to decode path",
                              err.c_str());
            err.clear();
        }
    }

    const int chunk = prompt_rows_ > 0 ? prompt_rows_ : kAttRows;
    int done = 0;
    while (done < r.n_tokens) {
        if (r.stop && r.stop()) break;
        const int take = std::min(chunk, r.n_tokens - done);
        const bool use_prompt_moe = prompt_rows_ > 0 && take > kMaxDecodeWindow;   // every card has its buffers
        cells_valid_ = std::min(cells_valid_, r.pos + done);
        if (!forward_rows(r.tokens + done, r.pos + done, take, /*want_logits=*/false, use_prompt_moe, err)) {
            if (!r.more) release_prompt();
            return {model::Status::Error, err};
        }
        if (drafter_) {
            const int tap = std::min(take, kDsparkWindow);
            feat_pos0_ = r.pos + done + take - tap;
            feat_n_ = tap;
            if (!flush_features(r.pos + done + take, err)) {
                if (!r.more) release_prompt();
                return {model::Status::Error, err};
            }
        }
        done += take;
        if (r.progress) r.progress(done);
    }
    if (!join_moe(err)) return {model::Status::Error, err};
    for (int c = 0; c < nc_; ++c) {
        ToCard there{*this, c};
        if (!ck(cudaStreamSynchronize(stream_), "prefill sync", err)) return {model::Status::Error, err};
    }
    cells_valid_ = r.pos + done;
    if (!r.more) release_prompt();
    return {};
}

model::Result ErnieSession::set_logit_bias(const float* bias) {
    bias_on_ = bias != nullptr;
    if (!bias_on_) return {};
    const ToCard head{*this, m_.head_card()};   // the sampling reads the bias on the head card
    std::string err;
    if (!device_bias(d_bias_, bias, err)) return {model::Status::Error, err};
    return {};
}

model::Result ErnieSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (row < 0 || row >= last_window_n_) return {model::Status::Error, "ernie55: resample_row out of range"};
    const ToCard head{*this, m_.head_card()};   // the window's logits stand on the head card
    std::string err;
    if (allow_mask && !device_mask(d_mask_, allow_mask, err)) return {model::Status::Error, err};
    if (bias && !device_bias(d_resample_bias_, bias, err)) return {model::Status::Error, err};
    kernels::SamplerParams sp = sampling_;
    sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
    sp.allow_mask = allow_mask ? d_mask_ : nullptr;
    sp.counter = core::redraw_counter(sp.counter + (uint64_t) row, allow_mask != nullptr, bias != nullptr);
    const int32_t* hrow = history_len_ > 0 ? d_hist_ + (size_t) row * (size_t) history_len_ : nullptr;
    kernels::sample_tokens(d_logits_ + (size_t) row * g_.n_vocab, 1, g_.n_vocab, hrow, history_len_, sp, d_picks_,
                           stream_);
    if (!ck(cudaMemcpyAsync(&token, d_picks_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "resample copy",
            err) ||
        !ck(cudaStreamSynchronize(stream_), "resample sync", err))
        return {model::Status::Error, err};
    return {};
}

model::Result ErnieSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n <= 0 || row0 + n > last_window_n_)
        return {model::Status::Error, "ernie55: row_logprobs out of range"};
    const ToCard head{*this, m_.head_card()};   // the window's logits stand on the head card
    std::string err;
    cudaMemcpyAsync(d_picks_, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    kernels::row_logprobs(d_logits_ + (size_t) row0 * g_.n_vocab, n, g_.n_vocab, d_picks_, top, d_lp_out_,
                          d_lp_scratch_, stream_);
    cudaMemcpyAsync(out, d_lp_out_, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost,
                    stream_);
    if (!ck(cudaStreamSynchronize(stream_), "logprobs sync", err)) return {model::Status::Error, err};
    return {};
}

model::Result ErnieSession::copy_logits(int row, float* out) {
    if (row < 0 || row >= last_window_n_) return {model::Status::Error, "ernie55: copy_logits out of range"};
    const ToCard head{*this, m_.head_card()};   // the window's logits stand on the head card
    std::string err;
    cudaMemcpyAsync(out, d_logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_);
    if (!ck(cudaStreamSynchronize(stream_), "copy_logits sync", err)) return {model::Status::Error, err};
    return {};
}

}  // namespace basalt::models::ernie55
