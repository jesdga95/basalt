// src/models/hy4flash/session_decode.cpp - Session decode windows and drafts, history and logit bias, row resampling and logprobs, device bias and mask, and the draw.
#include "models/hy4flash/session_internal.hpp"

namespace basalt::models::hy4flash {

void Session::turn_count(int n) {
    if (!tier_) return;
    const int64_t h = tier_->hits(), lk = tier_->lookups();
    ((turn_tokens_ < kEarlyTokens) ? early_h_ : late_h_) += h - turn_h0_;
    ((turn_tokens_ < kEarlyTokens) ? early_l_ : late_l_) += lk - turn_l0_;
    turn_h0_ = h;
    turn_l0_ = lk;
    turn_tokens_ += n;
}

void Session::turn_report() {
    if (early_l_ + late_l_ > 0)
        basalt::log::info("basalt hy4flash", "turn decode hits: first %d tokens %.1f%% (%lld lookups), later %.1f%% (%lld lookups)", kEarlyTokens,
                          early_l_ ? 100.0 * early_h_ / early_l_ : 0.0, (long long) early_l_, late_l_ ? 100.0 * late_h_ / late_l_ : 0.0,
                          (long long) late_l_);
    turn_tokens_ = early_h_ = early_l_ = late_h_ = late_l_ = 0;
    if (tier_) { turn_h0_ = tier_->hits(); turn_l0_ = tier_->lookups(); }
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    const core::OnDevice on(m_.device());
    set_card(m_.head_card());   // DFLY HOOK: the drafter reads the caches of the head card's layers
    const model::Result r = dfly_.draft_begin(anchor, pos, n, cache_, stream_, rope_on_ ? text_rope(pos) : pos);   // [vision]
    early_window(anchor, pos);   // while the card runs the block
    set_card(0);
    return r;
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    const core::OnDevice on(m_.device());
    set_card(m_.head_card());
    const model::Result r = dfly_.draft_end(ids, conf, max_n, n, stream_, need);
    set_card(0);
    return r;
}

model::Result Session::decode_window(const model::DecodeRequest& r) {
    const core::OnDevice on(m_.device());
    if (r.n_tokens < 1) return {model::Status::Error, "hy4flash: an empty window"};
    std::string err;
    struct EndCall { Session& s; ~EndCall() { s.set_card(0); } } end_call{*this};   // the engine is served from card 0
    release_prompt();
    if (!ensure_slot_active(err)) return {model::Status::Error, "hy4flash: " + err};
    // The lossy routing flags apply to decode windows only: prompts route as the model does. set_card swaps lossy_
    // with the active card's slot, so both slots must be cleared on exit no matter which card is current then.
    struct Lossy {
        Session& s;
        ~Lossy() { s.lossy_ = nullptr; if (s.split_) s.cs_[1].lossy = nullptr; }
    } lossy{*this};
    lossy_ = tier_ && tier_->route_lossy() ? tier_.get() : nullptr;
    if (split_)   // card 1's layers use its own tier's routing: staged while it is not the active card
        cs_[1].lossy = cs_[1].tier && cs_[1].tier->route_lossy() ? cs_[1].tier.get() : nullptr;
    set_card(m_.head_card());   // the drafter runs there
    dfly_.begin_window(r.pos);   // DFLY HOOK
    for (int t0 = 0; t0 < r.n_tokens; t0 += kMaxWindow) {
        const int n = std::min(kMaxWindow, r.n_tokens - t0);
        dfly_.run(t0);   // DFLY HOOK
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        graphs_ = use_graphs_ && m_.diag_dump().empty() && !rope_on_ && n <= kMaxWindow && n <= arows_;
        const bool ran = run_rows(r.tokens + t0, n, r.pos + t0, head, err);
        graphs_ = false;
        if (!ran) return {model::Status::Error, "hy4flash: " + err};   // run_rows leaves the session on the head card
        dfly_.run(-1);   // DFLY HOOK
        if (!want) continue;
        if (!pick(r, t0, head, err)) return {model::Status::Error, "hy4flash: " + err};
        if (r.row_tokens)
            for (int i = 0; i < n; ++i) r.row_tokens[t0 + i] = picks_[(size_t) i];
        if (last && r.next_token) *r.next_token = picks_[(size_t) head - 1];
        if (last && r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost, stream_);
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "hy4flash: the window failed"};
    if (split_ && card_ != 0) cudaStreamSynchronize(cs_[0].stream);   // card 0's tail (idle by now) before the next call
    turn_count(r.n_tokens);
    return {};
}

// the tokens below `n` come back with a restored conversation: the Engram's history
model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    if (n < 0 || (n > 0 && tokens == nullptr)) return {model::Status::Error, "hy4flash: invalid history"};
    hist_.assign(tokens, tokens + n);
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    const core::OnDevice on(m_.device());
    ToCard head(*this, m_.head_card());   // the bias stands in the sampler's logits, on the head card
    bias_on_ = bias != nullptr;
    if (!bias_on_) return {};
    std::string e;
    if (!device_bias(d_bias_, bias, e)) return {model::Status::Error, "hy4flash: " + e};
    return {};
}

// a draw of one row again, with optional allow mask and/or bias override
model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    const core::OnDevice on(m_.device());
    std::string e;
    if (row < 0 || row >= last_rows_) return {model::Status::Error, "hy4flash: the row is not in the last window"};
    ToCard head(*this, m_.head_card());
    if (allow_mask && !device_mask(d_mask_, allow_mask, e)) return {model::Status::Error, "hy4flash: " + e};
    if (bias && !device_bias(d_resample_bias_, bias, e)) return {model::Status::Error, "hy4flash: " + e};
    bk::SamplerParams sp = sampling_;
    sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
    sp.allow_mask = allow_mask ? d_mask_ : nullptr;
    sp.counter += (uint64_t) row;
    if (!sp.greedy && sp.temperature > 0.f &&
        bk::sampler_list_len(sp.top_k, g_.n_vocab) > bk::kSamplerNarrowMax &&
        !bk::sampler_wide_reserve(g_.n_vocab, stream_))
        return {model::Status::Error, "hy4flash: out of device memory for the sampler"};
    bk::sample_tokens(logits_ + (size_t) row * g_.n_vocab, 1, (int) g_.n_vocab, history_len_ > 0 ? d_hist_ + (size_t) row * history_len_ : nullptr,
                      history_len_, sp, pick_ + 24, stream_);
    int32_t t = 0;
    if (cudaMemcpyAsync(&t, pick_ + 24, 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "hy4flash: the masked draw failed"};
    token = t;
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    const core::OnDevice on(m_.device());
    if (row < 0 || row >= last_rows_) return {model::Status::Error, "hy4flash: the session keeps the last window's logits only"};
    ToCard head(*this, m_.head_card());
    basalt::core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost);
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    const core::OnDevice on(m_.device());
    if (row0 < 0 || n < 1 || row0 + n > last_rows_) return {model::Status::Error, "hy4flash: the session keeps the last window's logits only"};
    ToCard head(*this, m_.head_card());
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, (int) g_.n_vocab);
    int32_t* d_pick = pick_ + 16;
    cudaMemcpyAsync(d_pick, picks, (size_t) n * 4, cudaMemcpyHostToDevice, stream_);
    bk::row_logprobs(logits_ + (size_t) row0 * g_.n_vocab, n, (int) g_.n_vocab, d_pick, top, d_out, lp_, stream_);
    cudaMemcpyAsync(out, d_out, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
    return cudaStreamSynchronize(stream_) == cudaSuccess ? model::Result{} : model::Result{model::Status::Error, "hy4flash: logprobs failed"};
}

// diagnostic: the stream drained. A window's weighted sum waits on the device for the word join_moe writes, so the MoE is
// joined first: a wait for the stream before it would never end.
void Session::diag_sync() {
    std::string e;
    if (!join_moe(e)) basalt::log::warn("basalt hy4flash", "--diag-dump: %s", e.c_str());
    cudaStreamSynchronize(stream_);
}

// diagnostic: a tensor of this call appended to <dir>/<name>.f32
void Session::dump(const std::string& name, const float* d, int64_t n) {
    std::vector<float> h((size_t) n);
    diag_sync();
    cudaMemcpyAsync(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    const std::string path = m_.diag_dump() + "/" + name + ".f32";
    std::FILE* f = std::fopen(path.c_str(), "ab");
    if (!f) {
        basalt::log::warn("basalt hy4flash", "--diag-dump: cannot write %s", path.c_str());
        return;
    }
    std::fwrite(h.data(), 4, h.size(), f);
    std::fclose(f);
}

bool Session::device_bias(float*& dev, const float* host, std::string& err) {
    const size_t bytes = (size_t) g_.n_vocab * sizeof(float);
    if (dev == nullptr) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) { cudaGetLastError(); err = "out of device memory for a logit bias"; return false; }
        bufs_.push_back(v);
        dev = (float*) v;
    }
    if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) { err = "the logit bias upload failed"; return false; }
    return true;
}

bool Session::device_mask(uint32_t*& dev, const uint32_t* host, std::string& err) {
    const size_t bytes = (((size_t) g_.n_vocab + 31u) / 32u) * sizeof(uint32_t);
    if (dev == nullptr) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) { cudaGetLastError(); err = "out of device memory for a grammar mask"; return false; }
        bufs_.push_back(v);
        dev = (uint32_t*) v;
    }
    if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) { err = "the grammar mask upload failed"; return false; }
    return true;
}

// The picks of the last `rows` rows of logits_ (row t of the window is draw counter + t0 + t).
bool Session::pick(const model::DecodeRequest& r, int t0, int rows, std::string& err) {
    if (!draw(r, t0, rows, stream_, err)) return false;
    picks_.assign((size_t) rows, 0);
    if (cudaMemcpyAsync(picks_.data(), pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess || core::window_sync::host_sync(stream_) != cudaSuccess) {
        err = "the pick failed";
        return false;
    }
    return true;
}

// The draws of those rows into pick_, queued on `st`.
bool Session::draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {   // the penalties' history of each row of the window
        const size_t n = (size_t) kMaxWindow * history_len_;
        if (d_hist_len_ < n) {
            if (d_hist_) {
                core::window_sync::host_sync(st);   // inside the window: freeing the history ends its queued draws
                cudaFree(d_hist_);
                d_hist_ = nullptr;
                d_hist_len_ = 0;
            }
            int* next = nullptr;
            if (cudaMalloc((void**) &next, n * 4) != cudaSuccess) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return false;
            }
            d_hist_ = next;
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * (size_t) history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice, st);
    }
    if (!sp.greedy && sp.temperature > 0.f &&
        bk::sampler_list_len(sp.top_k, g_.n_vocab) > bk::kSamplerNarrowMax &&
        !bk::sampler_wide_reserve(g_.n_vocab, st)) {
        err = "out of device memory for the sampler";
        return false;
    }
    sampling_ = sp;
    bk::sample_tokens(logits_, rows, (int) g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    return cudaGetLastError() == cudaSuccess || (err = "the draw failed", false);
}

}  // namespace basalt::models::hy4flash
