// src/models/mistral5/session_decode.cpp - a Mistral 5 session's decode windows, the sampling calls on a window's rows, the
// experts' reports and SLEEP.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "mistral5: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    stale_ = true;   // until the window is in
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        if (t0 > 0 && !settle(r.pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, nullptr, err)) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        head_rows_ = head;
        if (!want) continue;
        const int32_t* p = draw(r, t0, head, err, stream_);
        if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the pick failed"};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                              cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the window failed"};
    stale_ = false;
    return {};
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (stale_ && r.pos > 0) {
        err = stale().message;
        return false;
    }
    if (r.n_tokens < 1 || r.n_tokens > kRows) {
        err = "a batch segment's rows exceed kRows";
        return false;
    }
    if (r.pos + r.n_tokens > m_.context()) {
        err = "the window runs past the context";
        return false;
    }
    return settle(r.pos, err);
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    if (!prompt_end(err)) return false;
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(v.stream, err)) return false;
    stage_shared(v.w.tokens.data(), v.w.positions.data(), v.w.rows, 0, v.stream);
    bool any_head = false;
    batch_sessions_.clear();
    batch_sessions_.reserve((size_t) v.n);
    for (int i = 0; i < v.n; ++i) {
        auto* seg = static_cast<Session*>(v.ss[i]);
        batch_sessions_.push_back(seg);
        seg->stale_ = true;
        key.push_back((uint64_t) seg->keys_of(v.reqs[i].pos + v.reqs[i].n_tokens - 1));
        if (v.head[i] > 0) any_head = true;
    }
    key.push_back(any_head ? 1ull : 0ull);
    lookups_ += (int64_t) v.w.rows * g_.n_used * g_.n_moe;
    return true;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    const bool any_head = std::any_of(v.head, v.head + v.n, [](int h) { return h > 0; });
    view_ = &v;
    struct ClearView {
        const model::BatchView*& vp;
        ~ClearView() { vp = nullptr; }
    } clear{view_};
    try {
        embed_streams(m_.embedding(), sh_->w.io, v.w.rows, g_.n_embd, sh_->w.streams, v.stream);
        body(sh_->w, v.w.rows, any_head ? v.w.rows : 0, 0, true, sh_->blog);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return check(err);
}

void Session::batch_take(const model::BatchView& v, int i) {
    if (i == 0) {
        TierExperts* ex = m_.experts();
        ex->issue_copies();
        ex->end_window(v.w.rows, v.stream);
    }
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int h = v.head[i];
    const int64_t E = g_.n_embd, V = g_.n_vocab;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    head_rows_ = h;
    win_pos_ = r.pos;
    win_rows_ = r.n_tokens;
    win_tok_.assign(r.tokens, r.tokens + r.n_tokens);
    cudaMemcpyAsync(tap_, sh_->w.hn + (size_t) sg.row0 * E, (size_t) sg.rows * E * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (h == 0) return;
    cudaMemcpyAsync(logits_, sh_->blog + (size_t) (sg.row0 + sg.rows - h) * V, (size_t) h * V * 4, cudaMemcpyDeviceToDevice,
                    v.stream);
    if (r.logits)
        cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    return draw(v.reqs[i], 0, v.head[i], err, v.stream);
}

bool Session::batch_end(std::optional<cudaError_t> synced) {
    std::string err;
    const bool ok = synced.has_value() && *synced == cudaSuccess && !m_.experts()->failed(err);
    if (ok) {
        for (Session* seg : batch_sessions_) seg->stale_ = false;
    }
    batch_sessions_.clear();
    return ok;
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "mistral5: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: the row is not in the last window"};
    int32_t t = 0;
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_};
    if (!draws_.redraw(h, row, sampling_, allow_mask, bias, false, pick_ + 24, &t, e)) return {model::Status::Error, "mistral5: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_)
        return {model::Status::Error, "mistral5: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_};
    if (draws_.logprobs(h, row0, n, picks, top, lp_, d_out, pick_ + 16, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "mistral5: the log probabilities failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: no logits for that row"};
    if (core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "mistral5: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

std::string Session::info_words() const {
    core::ExpertTier* t = m_.tier();
    return core::tier_info_words({&t, 1}, m_.kv_fmt() == KvFmt::Fp8 ? "kv=fp8" : "kv=int8");
}

Session::ExpertCounts Session::expert_counts() const {
    const core::ExpertTier* t = m_.tier();
    if (t && m_.experts()->off_card()) return {t->hits(), t->lookups(), t->offloaded(), t->file_lookups()};
    return {lookups_, lookups_, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    core::ExpertTier* const t = m_.tier();
    return core::tier_cards({&t, 1});
}

// SLEEP: the card's expert copies go back to the driver (every expert is in RAM); WAKE takes them again, refilled with the
// ones it held.
model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string e;
    core::ExpertTier* t = m_.tier();
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (!prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    if (!m_.experts()->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: " + e};
    if (low) {
        t->lend_all();
    } else {
        if (!t->reclaim(e, true)) return {model::Status::Error, "mistral5: " + e};
        t->grow();
    }
    if (!m_.experts()->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: " + e};
    expert_slots = t->gpu_slots();
    return {};
}

}  // namespace basalt::models::mistral5
