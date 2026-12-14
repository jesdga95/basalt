// src/models/nemotronh/session_head.cpp - one nemotronh conversation's logits and what is drawn from them: the copied rows, the
// bias, resampling, log-probabilities, and the MTP block that drafts from the hidden rows the forward pass kept.
#include "models/nemotronh/session.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "models/nemotronh/kernels/ops.hpp"
#include "models/nemotronh/model.hpp"
#include "models/nemotronh/session_scratch.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

model::Result NemotronSession::copy_logits(int row, float* out) {
    if (!ran_) return {model::Status::Error, "nemotronh: no window has run, so there are no logits to read"};
    if (row < 0 || row >= logit_rows_)
        return {model::Status::Error, "nemotronh: row " + std::to_string(row) + " is outside the last window's " + std::to_string(logit_rows_) + " rows"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(out, rows_ + (size_t) row * n_vocab_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the logits copy failed"};
    return {};
}

model::Result NemotronSession::set_logit_bias(const float* bias) {
    bias_on_ = bias != nullptr;
    if (!bias_on_) return {};
    const size_t bytes = (size_t) n_vocab_ * sizeof(float);
    if (!d_bias_ && cudaMalloc(reinterpret_cast<void**>(&d_bias_), bytes) != cudaSuccess)
        return {model::Status::Error, "nemotronh: out of device memory for a logit bias"};
    if (cudaMemcpyAsync(d_bias_, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the logit bias upload failed"};
    host_bias_.assign(bias, bias + n_vocab_);
    return {};
}

model::Result NemotronSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (!ran_) return {model::Status::Error, "nemotronh: no window has run, so there is nothing to draw again"};
    if (row < 0 || row >= logit_rows_) return {model::Status::Error, "nemotronh: row " + std::to_string(row) + " is outside the last window"};
    if (allow_mask) {
        const size_t bytes = (((size_t) n_vocab_ + 31u) / 32u) * sizeof(uint32_t);
        if (!d_mask_ && cudaMalloc(reinterpret_cast<void**>(&d_mask_), bytes) != cudaSuccess)
            return {model::Status::Error, "nemotronh: out of device memory for a grammar mask"};
        if (cudaMemcpyAsync(d_mask_, allow_mask, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "nemotronh: the grammar mask upload failed"};
    }
    if (bias) {
        const size_t bytes = (size_t) n_vocab_ * sizeof(float);
        if (!d_resample_bias_ && cudaMalloc(reinterpret_cast<void**>(&d_resample_bias_), bytes) != cudaSuccess)
            return {model::Status::Error, "nemotronh: out of device memory for a resample bias"};
        if (cudaMemcpyAsync(d_resample_bias_, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "nemotronh: the resample bias upload failed"};
    }
    kernels::SamplerParams sp = sampling_;
    sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
    sp.allow_mask = allow_mask ? d_mask_ : nullptr;
    sp.counter = draws_++;
    kernels::sample_tokens(rows_ + (size_t) row * n_vocab_, 1, n_vocab_, nullptr, 0, sp, pick_, stream_);
    int32_t got = -1;
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(&got, pick_, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the masked draw failed"};
    token = got;
    return {};
}

model::Result NemotronSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (!ran_ || row0 < 0 || n < 1 || row0 + n > logit_rows_)
        return {model::Status::Error, "nemotronh: the session keeps the last window's logits only"};
    const size_t scratch = kernels::row_logprobs_scratch_floats(kMaxWindow, n_vocab_);
    if (!lp_ && (cudaMalloc(reinterpret_cast<void**>(&lp_), (scratch + (size_t) kMaxWindow * kernels::kLogprobStride) * sizeof(float)) != cudaSuccess ||
                 cudaMalloc(reinterpret_cast<void**>(&lp_pick_), kMaxWindow * sizeof(int32_t)) != cudaSuccess))
        return {model::Status::Error, "nemotronh: out of device memory for the log probabilities"};
    float* d_out = lp_ + scratch;
    if (cudaMemcpyAsync(lp_pick_, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the log probabilities failed"};
    kernels::row_logprobs(rows_ + (size_t) row0 * n_vocab_, n, n_vocab_, lp_pick_, top, d_out, lp_, stream_);
    if (cudaMemcpyAsync(out, d_out, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the log probabilities failed"};
    return {};
}

void NemotronSession::keep_hidden(const float* X, int T0, int T, int64_t pos) {
    const Geometry& g = g_;
    const DevTensor* on = model_.tensor("output_norm.weight");
    const int E = g.n_embd;
    for (int i = std::max(T0, T - kRing); i < T; ++i)
        kernels::rms_norm_rows(X + (size_t) i * E, (const float*) on->ptr, hring_ + (size_t) ((pos + i) % kRing) * E, 1, E,
                               g.rms_eps, stream_);
}

bool NemotronSession::mtp_rows(const float* hid, const int32_t* next, int Tm, int64_t cell0, bool logits, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, L0 = g.n_layers, L1 = g.n_layers + 1;
    const DevTensor *eh = need(L0, "nextn.eh_proj.weight", err), *en = need(L0, "nextn.enorm.weight", err),
                    *hn = need(L0, "nextn.hnorm.weight", err), *n0 = need(L0, "attn_norm.weight", err), *n1 = need(L1, "attn_norm.weight", err),
                    *sh = need(L1, "nextn.shared_head_norm.weight", err), *head = need(-1, "output.weight", err);
    if (!err.empty()) return false;
    Scratch* s = cur_;
    // eh_proj over [enorm(embedding of the next token) | hnorm(the hidden state)]
    if (!embed(next, Tm, mx_, err)) return false;
    kernels::rms_norm_rows(mx_, (const float*) en->ptr, me_, Tm, E, g.rms_eps, stream_);
    cudaMemcpy2DAsync(mcat_, 2 * E * sizeof(float), me_, E * sizeof(float), E * sizeof(float), Tm, cudaMemcpyDeviceToDevice, stream_);
    kernels::rms_norm_rows(hid, (const float*) hn->ptr, me_, Tm, E, g.rms_eps, stream_);
    cudaMemcpy2DAsync(mcat_ + E, 2 * E * sizeof(float), me_, E * sizeof(float), E * sizeof(float), Tm, cudaMemcpyDeviceToDevice, stream_);
    if (!proj(eh, mcat_, mx_, Tm, E, 2 * E, err)) return false;
    // the attention block over the MTP cache, then the MoE block
    kernels::rms_norm_rows(mx_, (const float*) n0->ptr, s->normed, Tm, E, g.rms_eps, stream_);
    if (!attention(L0, mtp_attn_, s->normed, s->mix, Tm, cell0, err)) return false;
    kernels::add_scaled(mx_, s->mix, nullptr, (int64_t) Tm * E, stream_);
    kernels::rms_norm_rows(mx_, (const float*) n1->ptr, s->normed, Tm, E, g.rms_eps, stream_);
    if (!moe(L1, s->normed, s->mix, Tm, err)) {
        finish_pending();
        return false;
    }
    kernels::add_scaled(mx_, s->mix, nullptr, (int64_t) Tm * E, stream_);
    bool ok = true;
    if (logits) {
        kernels::rms_norm_rows(mx_ + (size_t) (Tm - 1) * E, (const float*) sh->ptr, s->normed, 1, E, g.rms_eps, stream_);
        const bool wide = wide_;
        wide_ = false;
        ok = proj(head, s->normed, mlogits_, 1, g.n_vocab, E, err);
        wide_ = wide;
    }
    finish_pending();
    return ok && ck(cudaGetLastError(), "the MTP block", err);
}

bool NemotronSession::mtp_prompt(const int32_t* tokens, int T, int64_t pos, std::string& err) {
    // cell t reads the hidden state at t and the token at t + 1: this read covers cells pos - 1 .. pos + T - 2
    const Geometry& g = g_;
    const int E = g.n_embd;
    const DevTensor* on = model_.tensor("output_norm.weight");
    const int first = pos > 0 ? 0 : 1;   // no cell before position 0
    const int Tm = T - first;
    if (pos > 0)
        cudaMemcpyAsync(mh_, hring_ + (size_t) ((pos - 1) % kRing) * E, E * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    if (T > 1) kernels::rms_norm_rows(cur_->x, (const float*) on->ptr, mh_ + (size_t) (pos > 0 ? 1 : 0) * E, T - 1, E, g.rms_eps, stream_);
    keep_hidden(cur_->x, 0, T, pos);
    if (Tm > 0 && !mtp_rows(mh_, tokens + first, Tm, pos - 1 + first, false, err)) return false;
    mtp_next_ = pos + T - 1;
    return true;
}

model::Result NemotronSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    draft_ready_ = false;
    if (!mtp_ || n < 1 || pos < 1) return {};
    const Geometry& g = g_;
    const int E = g.n_embd;
    // the cells since the last one written: their hidden rows are in the ring, their next tokens the last window's
    int64_t first = std::max<int64_t>(mtp_next_, pos - kRing + 1);
    for (int64_t t = first; t < pos - 1; ++t)
        if (t + 1 < last_pos0_ || t + 1 >= last_pos0_ + last_T_) first = t + 1;   // a token this session never saw: skip ahead
    const int Tm = (int) (pos - first);
    std::vector<int32_t> next((size_t) Tm);
    for (int i = 0; i < Tm; ++i) {
        const int64_t t = first + i;
        next[(size_t) i] = t + 1 == pos ? anchor : last_tokens_[(size_t) (t + 1 - last_pos0_)];
        cudaMemcpyAsync(mh_ + (size_t) i * E, hring_ + (size_t) (t % kRing) * E, E * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    }
    std::string err;
    cur_ = s_.get();
    wide_ = false;
    if (!mtp_rows(mh_, next.data(), Tm, first, true, err)) return {model::Status::Error, err};
    mtp_next_ = pos;
    if (cudaMemcpyAsync(h_mlogits_.data(), mlogits_, h_mlogits_.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the draft's logits copy failed"};
    int best = 0;
    for (int v = 1; v < n_vocab_; ++v)
        if (h_mlogits_[(size_t) v] > h_mlogits_[(size_t) best]) best = v;
    double sum = 0.0;
    for (float v : h_mlogits_) sum += std::exp((double) v - h_mlogits_[(size_t) best]);
    draft_id_ = best;
    draft_conf_ = (float) (1.0 / sum);
    draft_ready_ = true;
    return {};
}

model::Result NemotronSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!draft_ready_) return {};
    n = std::min(max_n, 1);   // one MTP block, one draft
    if (n > 0) {
        ids[0] = draft_id_;
        if (conf) conf[0] = draft_conf_;
    }
    draft_ready_ = false;
    return {};
}

void NemotronSession::end_prompt() {
    if (core::ExpertTier* t = model_.tier()) t->grow();
}

}  // namespace basalt::models::nemotronh
