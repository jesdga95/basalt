// src/models/flint/session_decode.cpp - a Flint session's decode windows (its own and a batch's), the sampling calls
// on a window's rows.
#include "models/flint/session_internal.hpp"

#include "basalt/core/capture_or_direct.hpp"
#include "basalt/core/load_progress.hpp"

namespace basalt::models::flint {

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "flint: an empty window"};
    if (r.pos < 0 || r.pos > cells_valid_) return {model::Status::Error, "flint: the window starts past valid cells"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "flint: the window runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    std::string err;
    cells_valid_ = r.pos;
    stale_ = true;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, err)) return {model::Status::Error, "flint: " + err};
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
        head_rows_ = head;
        if (!want) {
            if (TierExperts* ex = m_.experts(); ex && ex->off_card() && !last && core::window_sync::host_sync(stream_) != cudaSuccess)
                return {model::Status::Error, "flint: the window failed"};
            continue;
        }
        const int32_t* p = draw(r, t0, head, err, stream_);
        if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "flint: the pick failed"};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "flint: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "flint: the window failed"};
    cells_valid_ = r.pos + r.n_tokens;
    stale_ = false;
    return {};
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (r.pos < 0 || r.pos > cells_valid_) {
        err = "the window starts past valid cells";
        return false;
    }
    if (stale_) {
        err = stale().message;
        return false;
    }
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) {
        err = b.message;
        return false;
    }
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    if (TierExperts* ex = m_.experts(); ex && !ex->begin_window(v.stream, err)) return false;
    key.push_back((uint64_t) stage(v.w.tokens.data(), v.w.rows, 0, v.w.positions.data()));
    batch_cells_.clear();
    for (int i = 0; i < v.n; ++i)
        batch_cells_.emplace_back(static_cast<Session*>(v.ss[i]), v.reqs[i].pos + v.reqs[i].n_tokens);
    for (int i = 0; i < v.n; ++i) {
        Session& s = *static_cast<Session*>(v.ss[i]);
        s.cells_valid_ = v.reqs[i].pos;
        s.stale_ = true;
    }
    return true;
}

bool Session::batch_end(std::optional<cudaError_t> synced) {
    const bool ok = synced == cudaSuccess;
    for (const auto& [s, end] : batch_cells_) {
        if (ok) s->cells_valid_ = end;
        s->stale_ = !ok;
    }
    batch_cells_.clear();
    return ok;
}

bool Session::batch_forward(const model::BatchView& v, std::string&) {
    view_ = &v;
    body(v.w.rows, v.w.rows, full_keys_of(v.w.max_pos), sh_->blog);
    view_ = nullptr;
    return true;
}

void Session::batch_take(const model::BatchView& v, int i) {
    if (TierExperts* ex = m_.experts(); ex && i == 0) {   // once a window, after its launch
        ex->issue_copies();
        ex->end_window(v.w.rows, v.stream);
    }
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int h = v.head[i];
    const int64_t V = g_.n_vocab;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    head_rows_ = h;
    if (h == 0) return;
    cudaMemcpyAsync(logits_, sh_->blog + (size_t) (sg.row0 + sg.rows - h) * V, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "flint: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "flint: the row is not in the last window"};
    int32_t t = 0;
    if (!draws_.redraw(head_rows(), row, sampling_, allow_mask, bias, false, pick_ + 24, &t, e))
        return {model::Status::Error, "flint: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_) return {model::Status::Error, "flint: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    if (draws_.logprobs(head_rows(), row0, n, picks, top, lp_, d_out, pick_ + 16, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "flint: the log probabilities failed"};
    return {};
}

// the KV format and the experts' placement (a community row reads both)
std::string Session::info_words() const {
    const std::string room = m_.elastic_room_bytes() > 0
        ? " " + core::kv_room_word(core::LoadProgress::cuda(m_.device()), m_.elastic_room_bytes(), m_.elastic_room_tokens()) : std::string();
    const core::ExpertTier& t = *m_.tier();
    return "expert_slots=" + std::to_string(t.gpu_slots()) + " expert_slots_primary=" + std::to_string(t.slots()) + " ram_experts_mib=" +
           std::to_string(t.ram_bytes() >> 20) + " kv=fp16 " + program::spill_words(t.spill()) + room;
}

// SLEEP / WAKE: every weight stays on the card, so the session has nothing to lend: ok, no slots, SLEEP goes on to the
// driver, and the off-card doorbell thread parks while asleep.
model::Result Session::set_low_memory(bool low, int64_t&) {
    if (TierExperts* ex = m_.experts(); ex && !low) ex->set_parked(false);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "flint: the session stream failed"};
    if (TierExperts* ex = m_.experts(); ex && low) ex->set_parked(true);
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "flint: no logits for that row"};
    if (core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "flint: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    if (n < 0 || n > m_.context() || (n > 0 && !tokens)) return {model::Status::Error, "flint: invalid history"};
    if (n == 0) hist_.clear();
    else hist_.assign(tokens, tokens + n);
    cells_valid_ = std::min(cells_valid_, n);
    return {};
}

}  // namespace basalt::models::flint
