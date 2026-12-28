// src/models/flint/session_prompt.cpp - a Flint session's prompt: the chunks of the canonical grid.
#include "models/flint/session_internal.hpp"

namespace basalt::models::flint {

// A prompt read in pieces of the canonical grid (each ends at the next multiple of kChunk of the absolute position): a
// piece of more rows than a decode window runs the prompt path, a shorter one decode windows, so a prompt's rows take
// the same arithmetic in one call or one call a piece. A piece read beside batch windows (r.beside, on a worker thread)
// runs on the prompt path's stream, paced, or (a decode window's rows) on the side scratch launched direct: it shares
// no scratch, stream or graph with the windows.
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::optional<core::OnDevice> on;
    if (r.beside) on.emplace(m_.device());
    if (r.pos < 0 || r.pos > cells_valid_ || r.n_tokens < 0)
        return {model::Status::Error, "flint: the prompt starts past valid cells"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "flint: the prompt runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    cells_valid_ = r.pos;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    std::string err;
    const cudaStream_t ps = r.beside ? sh_->prompt.beside_stream() : stream_;
    if (r.beside && cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "flint: the session stream failed"};
    int windows = 0, t0 = 0;
    for (; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        const int n = (int) std::min<int64_t>(r.n_tokens - t0, (at / kChunk + 1) * kChunk - at);
        if (n > kRows) {   // the prompt path
            if (!sh_->prompt.begin(ps, err)) return {model::Status::Error, "flint: " + err};
            struct End {
                PromptPath& p;
                ~End() { p.end(); }
            } end{sh_->prompt};
            try {
                sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ps, r.beside);
            } catch (const std::exception& e) {
                return {model::Status::Error, std::string("flint: the prompt: ") + e.what()};
            }
            if (!check(err)) return {model::Status::Error, "flint: " + err};
            if (cudaStreamSynchronize(ps) != cudaSuccess) return {model::Status::Error, "flint: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            head_rows_ = 0;   // no logits for these rows
        } else if (r.beside) {   // the side scratch, launched direct (a graph holds the scratch it was captured on)
            if (!sh_->side) return {model::Status::Error, "flint: a chunk beside the windows of a start without them"};
            x_ = sh_->side.get();
            const int64_t keys = stage(r.tokens + t0, n, at, nullptr);
            body(n, 0, keys, logits_);
            x_ = sh_.get();
            if (!check(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "flint: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        } else {
            if (!forward(r.tokens + t0, n, at, 0, err)) return {model::Status::Error, "flint: " + err};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            ++windows;
        }
        t0 += n;
        if (r.progress && (n > kRows || windows % 64 == 0 || t0 == r.n_tokens)) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "flint: the prompt failed"};
            cells_valid_ = r.pos + t0;
            r.progress(t0);
        }
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "flint: the prompt failed"};
    cells_valid_ = r.pos + t0;
    stale_ = false;
    return {};
}

}  // namespace basalt::models::flint
