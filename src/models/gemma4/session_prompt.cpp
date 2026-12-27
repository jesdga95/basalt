// src/models/gemma4/session_prompt.cpp - a Gemma 4 session's prompt: the chunks of the canonical grid, an image's encoding
// and its rows.
#include "models/gemma4/session_internal.hpp"

#include "basalt/vision/video.hpp"

namespace basalt::models::gemma4 {

// A prompt read in pieces of the canonical grid (each ends at the next multiple of kChunk of the absolute position): a
// piece of more rows than a decode window runs the prompt path, a shorter one decode windows, so a prompt's rows take
// the same arithmetic in one call or one call a piece. A piece read beside batch windows (r.beside, on a worker thread)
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
    cells_valid_ = r.pos;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    std::string err;
    const cudaStream_t ps = r.beside ? sh_->prompt.beside_stream() : stream_;
    if (r.beside && cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "gemma4: the session stream failed"};
    if (r.n_images > 0 && g_.bidir_vision)
        return {model::Status::Error, "gemma4: a picture that attends both ways is read on its own"};
    int windows = 0, t0 = 0;
    std::vector<PromptPath::PictureRows> pics;   // the piece's
    for (; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        const int n = (int) std::min<int64_t>(r.n_tokens - t0, (at / kChunk + 1) * kChunk - at);
        picture_rows(r, at, n, pics);
        if (n > kRows || !pics.empty()) {   // the prompt path
            if (!sh_->prompt.begin(ps, err)) return {model::Status::Error, "gemma4: " + err};
            struct End {
                PromptPath& p;
                ~End() { p.end(); }
            } end{sh_->prompt};
            try {
                sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ps, r.beside, pics);
            } catch (const std::exception& e) {
                return {model::Status::Error, std::string("gemma4: the prompt: ") + e.what()};
            }
            if (!check(err)) return {model::Status::Error, "gemma4: " + err};
            if (cudaStreamSynchronize(ps) != cudaSuccess) return {model::Status::Error, "gemma4: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            for (const PromptPath::PictureRows& p : pics)   // as a picture read on its own leaves them
                std::fill_n(hist_.end() - n + p.at, p.n, g_.image_token);
            win_rows_ = 0;     // no drafter state and no logits for these rows
            head_rows_ = 0;
        } else if (r.beside) {   // the side scratch, launched direct (a graph holds the scratch it was captured on)
            if (!sh_->side) return {model::Status::Error, "gemma4: a chunk beside the windows of a start without them"};
            x_ = sh_->side.get();
            const int64_t keys = stage(r.tokens + t0, n, at, nullptr);
            body(n, 0, keys, logits_, tap_);
            x_ = sh_.get();
            if (!check(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            win_pos_ = at;
            win_rows_ = n;
        } else {
            if (!forward(r.tokens + t0, n, at, 0, err)) return {model::Status::Error, "gemma4: " + err};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            win_pos_ = at;
            win_rows_ = n;
            ++windows;
        }
        t0 += n;
        if (r.progress && (n > kRows || windows % 64 == 0 || t0 == r.n_tokens)) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the prompt failed"};
            cells_valid_ = r.pos + t0;
            r.progress(t0);
        }
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the prompt failed"};
    cells_valid_ = r.pos + t0;
    stale_ = false;
    return {};
}

void Session::picture_rows(const model::PrefillRequest& r, int64_t at, int n, std::vector<PromptPath::PictureRows>& out) const {
    out.clear();
    for (int i = 0; i < r.n_images; ++i) {
        const model::PrefillImageSpan& s = r.images[i];
        const int64_t a = std::max<int64_t>(s.pos, at), b = std::min<int64_t>(s.pos + s.n_rows, at + n);
        if (a < b) out.push_back({(int) (a - at), (int) (b - a), s.rows + (size_t) (a - s.pos) * g_.n_embd});
    }
}

// ---- [vision] images (vision.hpp, vision_encoder.hpp): a picture's rows stand in for its <|image|> tokens' embeddings.
// Where the window layers attend both ways among them they are read as one prompt chunk of their own (prefill_embeddings);
// else the server hands them to prefill_chunk among the text's tokens (prefill_pictures_as_text).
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

model::Result Session::encode_video(const std::string& path, double fps, int max_frames,
                                    const std::function<bool(const std::vector<float>& rows, int n)>& group, int& groups,
                                    model::ImageGrid& grid, std::vector<double>& times) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "gemma4: started without --vision"};
    const int cap = max_frames > 0 ? std::min(max_frames, g_.video_max_frames) : g_.video_max_frames;
    basalt::vision::VideoOptions vo;
    vo.sample = [fps, cap](int64_t total, double src_fps) { return sample_video_frames(total, src_fps, fps, cap); };
    vo.canvas = [](int w, int h) { return basalt::vision::Size{w, h}; };   // the encoder resizes to its own plan
    vo.max_held_pixels = 1ll << 30;
    basalt::vision::Video v;
    std::string err;
    if (!basalt::vision::read_video(path, vo, v, err)) return {model::Status::Error, "gemma4: " + err};
    const int n = (int) v.indices.size();
    ImagePlan plan;
    if (!enc.encode_frames(v.frames, n, v.canvas.w, v.canvas.h, g_.video_cells, group, plan, err))
        return {model::Status::Error, "gemma4: " + err};
    groups = n;
    grid = {plan.cols, plan.rows};
    times.clear();
    times.reserve((size_t) n);
    const double rate = v.fps > 0.0 ? v.fps : 24.0;
    for (int i = 0; i < n; ++i) times.push_back((double) v.indices[(size_t) i] / rate);
    return {};
}

model::Result Session::encode_audio(const std::string& path,
                                    const std::function<bool(const std::vector<float>& rows, int n)>& chunk,
                                    std::vector<int>& chunk_rows) {
    AudioEncoder& enc = m_.audio_encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "gemma4: audio encoder not staged"};
    std::string err;
    if (!enc.encode_file(path, chunk, chunk_rows, err)) return {model::Status::Error, "gemma4: " + err};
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
        sh_->prompt.picture(rows, n_rows, pos, g_.bidir_vision, caches_, stream_);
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
