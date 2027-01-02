// src/models/gemma4/session_prompt.cpp - a Gemma 4 session's prompt: the chunks of the canonical grid, an image's encoding
// and its rows.
#include "models/gemma4/session_internal.hpp"
#include "basalt/core/cuda_error.hpp"

namespace basalt::models::gemma4 {

// A prompt read in pieces of the canonical grid (each ends at the next multiple of kChunk of the absolute position): a
// piece that reaches past its chunk's first decode window of rows runs the prompt path, one within them decode windows,
// so a prompt's rows take the same arithmetic in one call, one call a piece, or calls cut past a chunk's first window
// (a conversation resumed at its turn checkpoint). A piece read beside batch windows (r.beside, on a worker thread)
// runs on the prompt path's stream, paced, or (a decode window's rows) on the side scratch launched direct: it shares
// no scratch, stream or graph with the windows.
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::optional<core::OnDevice> on;
    if (r.beside) on.emplace(m_.device());
    if (r.pos < 0 || r.pos > cells_valid_ || r.n_tokens < 0)
        return {model::Status::Error, "gemma4: the prompt starts past valid cells"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "gemma4: the prompt runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    if (r.pos == 0) set_swa_skip(0, 0);
    cells_valid_ = r.pos;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    std::string err;
    const cudaStream_t ps = r.beside ? sh_->prompt.beside_stream() : stream_;
    if (r.beside) {
        if (const cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess)
            return {model::Status::Error, core::cuda_error_message("gemma4", "the session stream failed", e)};
    }
    int windows = 0, t0 = 0;
    bool prompt_active = false;
    struct PromptGuard {
        PromptPath& p;
        bool& active;
        ~PromptGuard() {
            if (active) {
                p.end();
                active = false;
            }
        }
    } prompt_guard{sh_->prompt, prompt_active};
    for (; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        const int n = (int) std::min<int64_t>(r.n_tokens - t0, (at / kChunk + 1) * kChunk - at);
        if ((at + n - 1) % kChunk >= kRows) {   // the prompt path
            if (!prompt_active) {
                if (!sh_->prompt.begin(ps, err)) return {model::Status::Error, "gemma4: " + err};
                prompt_active = true;
            }
            try {
                sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ps, r.beside);
            } catch (const std::exception& e) {
                return {model::Status::Error, std::string("gemma4: the prompt: ") + e.what()};
            }
            if (!check(err)) return {model::Status::Error, "gemma4: " + err};
            if (const cudaError_t e = cudaStreamSynchronize(ps); e != cudaSuccess)
                return {model::Status::Error, core::cuda_error_message("gemma4", "the prompt failed", e)};
            if (r.beside) {
                sh_->prompt.end();
                prompt_active = false;
            }
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            win_rows_ = 0;     // no drafter state and no logits for these rows
            head_rows_ = 0;
        } else if (r.beside) {   // the side scratch, launched direct (a graph holds the scratch it was captured on)
            if (!sh_->side) return {model::Status::Error, "gemma4: a chunk beside the windows of a start without them"};
            x_ = sh_->side.get();
            const int64_t keys = stage(r.tokens + t0, n, at, nullptr);
            body(n, 0, keys, logits_, tap_);
            x_ = sh_.get();
            if (!check(err)) return {model::Status::Error, "gemma4: " + err};
            if (const cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess)
                return {model::Status::Error, core::cuda_error_message("gemma4", "the prompt failed", e)};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            win_pos_ = at;
            win_rows_ = n;
        } else {
            if (prompt_active) {
                sh_->prompt.end();
                prompt_active = false;
            }
            if (!forward(r.tokens + t0, n, at, 0, err)) return {model::Status::Error, "gemma4: " + err};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            win_pos_ = at;
            win_rows_ = n;
            ++windows;
        }
        t0 += n;
        if (r.progress && (n > kRows || windows % 64 == 0 || t0 == r.n_tokens)) {
            if (const cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess)
                return {model::Status::Error,
                        core::cuda_error_message("gemma4", "the prompt failed before reporting progress", e)};
            cells_valid_ = r.pos + t0;
            r.progress(t0);
        }
    }
    if (const cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess)
        return {model::Status::Error, core::cuda_error_message("gemma4", "the prompt failed at the final sync", e)};
    cells_valid_ = r.pos + t0;
    stale_ = false;
    return {};
}

// ---- [vision] images (vision.hpp, vision_encoder.hpp): a picture's rows stand in for its <|image|> tokens' embeddings,
// read as one prompt chunk whose window layers attend both ways among them.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "gemma4: started without --vision"};
    std::string err;
    int w = 0, h = 0;
    if (!enc.encode(data, bytes, rows, n_rows, w, h, err)) return {model::Status::Error, "gemma4: " + err};
    grid = {};                                  // rows stand as a sequence; the canvas still tells what was kept
    grid.w = w;
    grid.h = h;
    return {};
}

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (pos < 0 || pos > cells_valid_) return {model::Status::Error, "gemma4: the picture starts past valid cells"};
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1 || n_rows > kChunk) return {model::Status::Error, "gemma4: a picture of more rows than a prompt chunk"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "gemma4: the prompt runs past the context"};
    if (model::Result b = kv_back(pos + n_rows); !b.ok()) return b;
    cells_valid_ = pos;
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in
    std::string berr;
    if (!sh_->prompt.begin(stream_, berr)) return {model::Status::Error, "gemma4: " + berr};
    struct End {
        PromptPath& p;
        ~End() { p.end(); }
    } end{sh_->prompt};
    try {
        sh_->prompt.picture(rows, n_rows, pos, caches_, stream_);
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("gemma4: the picture: ") + e.what()};
    }
    std::string err;
    if (!check(err)) return {model::Status::Error, "gemma4: " + err};
    hist_.insert(hist_.end(), (size_t) n_rows, g_.image_token);
    win_rows_ = 0;     // no drafter state and no logits for these rows
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the picture failed"};
    cells_valid_ = pos + n_rows;
    stale_ = false;
    return {};
}

}  // namespace basalt::models::gemma4
