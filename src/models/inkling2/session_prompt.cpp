// src/models/inkling2/session_prompt.cpp - a session's reads: prefill chunks, windows, images and embeddings.
#include "models/inkling2/session_internal.hpp"
#include "basalt/core/cuda_error.hpp"

namespace basalt::models::inkling2 {

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::optional<core::OnDevice> on;
    if (r.beside) on.emplace(m_.device());
    std::unique_lock<std::recursive_mutex> place(m_.placement_mu());
    if (r.pos < 0 || r.pos > cells_valid_ || r.n_tokens < 0)
        return {model::Status::Error, "inkling2: the prompt starts past valid cells"};
    if (stale_ && r.pos > 0) return stale();
    if (m_.wedged()) return wedged();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "inkling2: the prompt runs past the context"};
    const int grid = prefill_window_rows();
    // the piece ending at `at` + up to `left` rows: the grid's, or the whole read
    const auto piece = [&](int64_t at, int64_t left) { return (int) (grid > 0 ? std::min<int64_t>(left, (at / grid + 1) * grid - at) : left); };
    const bool staged = sh_->prompt && r.n_tokens > window_read();
    if (r.beside && (piece(r.pos, r.n_tokens) != r.n_tokens || !staged))
        return {model::Status::Error, "inkling2: a read beside the windows is one prompt-path piece of the grid"};
    if (heat_tally_) settle_window(r.pos);
    if (!restart_positions(r.pos + std::max(r.n_tokens, r.total_tokens), r.pos)) return wedged();
    if (std::string e; !ensure_positions(r.pos + r.n_tokens, e)) return grow_failed(e);
    // a request's start: the copies follow the lookups so far (a staged read takes the loan's memory back first)
    if (heat_tally_ && !staged) rebalance_copies(r.pos + r.n_tokens, true);
    if (m_.wedged()) return wedged();
    cells_valid_ = r.pos;
    hist_.resize((size_t) r.pos);
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    tally_dirty_ = true;
    int done = 0;
    while (done < r.n_tokens) {
        if (done > 0 && r.stop && r.stop()) break;
        const int64_t at = r.pos + done;
        const int n = piece(at, r.n_tokens - done);
        if (done > 0 && r.yield && r.yield->requested && r.yield->requested(done, n)) {   // a grid boundary gives way
            r.yield->tokens = done;
            r.yield->chunk_rows = 0;
            break;
        }
        model::Result res;
        if (sh_->prompt && n > window_read()) {   // PROMPT HOOK; a failed read's rows are no prefix to go on from
            model::PrefillRequest q = r;
            q.tokens = r.tokens + done;
            q.n_tokens = n;
            q.pos = at;
            q.total_tokens = r.total_tokens - done;
            if (grid > 0) {   // one chunk: the call reports and gives way between pieces
                q.yield = nullptr;
                q.chunk_rows = 0;
                q.progress = nullptr;
            }
            PromptRunner::Prepare prepare;
            if (heat_tally_)
                prepare = [&] {
                    const std::lock_guard<std::recursive_mutex> held(m_.placement_mu());
                    if (!recall_loan(at)) return false;
                    rebalance_copies(at + n, true);
                    return !m_.wedged();
                };
            if (r.beside) {   // the piece runs while the windows do: the placement is theirs meanwhile
                if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "inkling2: the session stream failed"};
                place.unlock();
            }
            res = sh_->prompt->read(q, hist_, vc_, dspark_, stream_, prepare);
            if (grid == 0) {   // the call's own yield and progress
                stale_ = !res.ok();
                if (!res.ok()) hist_.resize((size_t) r.pos);
                else cells_valid_ = (int64_t) hist_.size();
                return res;
            }
        } else {
            res = read_windows(r, done, n);
        }
        if (!res.ok()) {
            hist_.resize((size_t) r.pos);
            return res;
        }
        cells_valid_ = (int64_t) hist_.size();
        done += n;
        if (grid > 0 && r.progress) r.progress(done);
    }
    stale_ = false;
    return {};
}

// Rows [t0, t0 + n) of a read as decode windows on the session's scratch.
model::Result Session::read_windows(const model::PrefillRequest& r, int t0, int n) {
    std::string err;
    if (!admit(err)) return {model::Status::Error, "inkling2: " + err};
    const Admitted held{*this};
    for (int t = t0; t < t0 + n; t += kWindowRows) {
        if (r.stop && r.stop()) break;
        const int k = std::min(kWindowRows, t0 + n - t);
        if (!forward(r.tokens + t, nullptr, k, r.pos + t, 0, err, false)) return {model::Status::Error, "inkling2: " + err};
        if (heat_tally_) fold_rows(k);
        for (int i = 0; i < k; ++i) hist_.push_back(r.tokens[t + i]);
        if (r.progress && (((t - t0) / kWindowRows) % 64 == 63 || t + k == t0 + n)) {
            if (const cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess)
                return {model::Status::Error,
                        core::cuda_error_message("inkling2", "the prompt failed before reporting progress", e)};
            r.progress(t + k);
        }
    }
    return end_call("the prompt failed");
}

// ---- [vision] images (vision.hpp, vision_encoder.hpp): a picture's rows stand in for its pad tokens' embeddings, taken
// as they are (no embedding norm); the history holds the pad token at their positions.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    if (m_.wedged()) return wedged();
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "inkling2: started without --vision"};
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
    std::string err;
    if (!feed_heat()) return wedged();   // the encoder's room sends the lowest-ranked copies back
    if (!enc.encode(data, bytes, rows, n_rows, grid, err)) return {model::Status::Error, "inkling2: " + err};
    if (n_rows <= 0 || rows.size() != (size_t) n_rows * (size_t) g_.n_embd)
        return {model::Status::Error, "inkling2: the projector's rows are not the model's width"};
    return {};
}

void Session::images_done() {
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
    for (Session* o : sh_->heat_sessions) o->settle_hits();   // the refill places copies again
    m_.encoder().release();
}

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (pos < 0 || pos > cells_valid_ || n_rows < 0)
        return {model::Status::Error, "inkling2: the picture starts past valid cells"};
    if (stale_ && pos > 0) return stale();
    if (m_.wedged()) return wedged();
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "inkling2: the picture runs past the context"};
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
    if (heat_tally_) settle_window(pos);
    if (std::string e; !ensure_positions(pos + n_rows, e)) return grow_failed(e);
    cells_valid_ = pos;
    hist_.resize((size_t) pos);
    stale_ = true;
    if (sh_->prompt && n_rows > kChunkRead) {
        PromptRunner::Prepare prepare;
        if (heat_tally_) prepare = [&] { return recall_loan(pos); };
        const model::Result res = sh_->prompt->read_rows(rows, n_rows, pos, g_.image_token, hist_, vc_, dspark_, stream_, prepare);
        stale_ = !res.ok();
        if (!res.ok()) hist_.resize((size_t) pos);
        else cells_valid_ = (int64_t) hist_.size();
        return res;
    }
    std::string err;
    if (!admit(err)) return {model::Status::Error, "inkling2: " + err};
    const Admitted held{*this};
    for (int at = 0; at < n_rows; at += kWindowRows) {
        const int n = std::min(kWindowRows, n_rows - at);
        if (!forward(nullptr, rows + (size_t) at * g_.n_embd, n, pos + at, 0, err)) return {model::Status::Error, "inkling2: " + err};
        if (heat_tally_) fold_rows(n);
        for (int i = 0; i < n; ++i) hist_.push_back(g_.image_token);
    }
    const model::Result res = end_call("the image rows failed");
    if (res.ok()) {
        cells_valid_ = pos + n_rows;
        stale_ = false;
    }
    return res;
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "inkling2: " + e};
    return {};
}

}  // namespace basalt::models::inkling2
