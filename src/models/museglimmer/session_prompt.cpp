// src/models/museglimmer/session_prompt.cpp - a Muse Glimmer session's prompt: the chunks of the canonical grid.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/vision/video.hpp"

namespace basalt::models::museglimmer {

// A prompt read in pieces of the canonical grid (each ends at the next grid boundary): a
// piece that reaches past its chunk's first decode window of rows runs the prompt path, one within them decode windows,
// so a prompt's rows take the same arithmetic in one call, one call a piece, or calls cut past a chunk's first window
// (the server's turn checkpoint). A piece read beside batch windows (r.beside, on a worker thread)
// runs on the prompt path's stream, paced, or (a decode window's rows) on the side scratch launched direct: it shares
// no scratch, stream or graph with the windows. A prompt-path piece that ends a drafter ring's cells or more before
// the read's stop (the call's last token, and the rows the request says follow it) passes the drafter by: no block
// reaches its rows (draft_reaches), so its taps and its commit are left out and the rings start again after it. One
// that ends before that stop gives no logits and leaves only its keys and values (and its taps, where they are taken),
// also when a stop ends the read there: the rows after it, a decode window and a saved state read nothing else of it. So
// the model's last layer ends at them (PromptPath::forward's kv_only).
// Pieces with pictures always run the prompt path, even inside the first window.
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::optional<core::OnDevice> on;
    if (r.beside) on.emplace(m_.device());
    if (stale_ && r.pos > 0) return stale();
    keep_before(r.pos);
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    mirrored_ = std::min<int64_t>(mirrored_, r.pos);
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    if (ds_) ds_->rewind(r.pos);   // even an interrupted read supersedes the last offer
    std::string err;
    const cudaStream_t ps = r.beside ? sh_->prompt.beside_stream() : stream_;
    if (r.beside) cudaStreamSynchronize(stream_);   // after the session's own work
    const bool pipeline = !r.beside && !r.between && split_ahead(m_.pack(), m_.cut(), m_.has_drafter());
    bool staged = false;
    const int64_t end = r.pos + r.n_tokens + std::max<int64_t>(r.rows_after, 0);   // the read's stop
    int windows = 0;
    const int grid = prompt_grid(m_.flags().prompt_cache_every);
    if (r.n_images > 0) m_.encoder().release();   // the prompt path's buffers back, should a request read rows without images_done
    std::vector<PromptPath::PictureRows> pics;    // the piece's
    for (int t0 = 0; t0 < r.n_tokens;) {
        // Drain a chunk already started on the first card, but never start another after a stop.
        const bool stop = r.stop && r.stop();
        if (stop && !staged) break;
        const int64_t at = r.pos + t0;
        const int n = (int) std::min<int64_t>(r.n_tokens - t0, (at / grid + 1) * grid - at);
        pics.clear();
        for (int i = 0; i < r.n_images; ++i) {
            const model::PrefillImageSpan& s = r.images[i];
            const int64_t a = std::max(s.pos, at), b = std::min(s.pos + s.n_rows, at + n);
            if (a < b) pics.push_back({(int) (a - at), (int) (b - a), s.rows + (size_t) (a - s.pos) * g_.n_embd});
        }
        if ((at + n - 1) % grid >= kRows || !pics.empty()) {   // the prompt path
            const int left = r.n_tokens - t0 - n;
            const int next = pipeline && !stop && left > kRows ? std::min(grid, left) : 0;
            const bool drafted = ds_ && draft_reaches(*ds_, at, n, end);
            const bool next_drafted = next && ds_ && draft_reaches(*ds_, at + n, next, end);
            const bool kv_only = at + n < end;
            try {
                if (m_.cut().split()) split_prompt(r.tokens + t0, nullptr, n, at, drafted, kv_only, staged, next, next_drafted);
                else sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ps, r.beside, -1, adapter_, drafted, kv_only, pics);
                staged = next > 0;
                if (drafted) sh_->prompt.draft_commit(*ds_, n, at, ps, staged);
                else if (ds_) note_skip(*ds_, at, n);
            } catch (const std::exception& e) {
                if (pipeline) {
                    cudaStreamSynchronize(ps);
                    split_sync();
                }
                return {model::Status::Error, std::string("museglimmer: the prompt: ") + e.what()};
            }
            if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
            if (cudaStreamSynchronize(ps) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            for (const PromptPath::PictureRows& p : pics) std::fill_n(hist_.end() - n + p.at, p.n, g_.image_token);
            head_rows_ = 0;     // no logits for these rows
        } else if (r.beside) {   // the side scratch, launched direct (a graph holds the scratch it was captured on)
            if (!sh_->side) return {model::Status::Error, "museglimmer: a chunk beside the windows of a start without them"};
            x_ = sh_->side.get();
            stage(r.tokens + t0, n, at, nullptr);
            body(n, 0, logits_);
            draft_commit(x_->draft.dacc, n, at, stream_);
            x_ = sh_.get();
            if (!check(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        } else {
            if (!forward(r.tokens + t0, n, at, 0, err)) return {model::Status::Error, "museglimmer: " + err};
            draft_commit(x_->draft.dacc, n, at, stream_);
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            ++windows;
        }
        t0 += n;
        if (r.progress && (n > kRows || windows % 64 == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
        if (stop) break;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
    if (m_.kv_host_vmm()) sh_->prompt.free_kv_prefetch();
    stale_ = false;
    return {};
}

// ---- [vision] pictures (vision/encoder.hpp): each <|patch|> run's rows are the projector's, read in place of the tokens'
// embeddings after their norm, at plain sequential positions and under the causal mask, as a prompt's chunks are.
model::Result Session::lend_encoder() {
    vision::ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "museglimmer: started without --vision"};
    // ENC runs between calls. Drain prompt and decode streams before reusing their shared staging planes.
    if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "museglimmer: the session streams failed"};
    Shared* sh = sh_.get();
    const uint64_t spare = m_.card_spare();
    const bool drop_graphs = m_.kv_host_vmm() && m_.kv_alias_prompt() && alone();
    enc.set_lender({[this, sh, spare, drop_graphs](uint64_t want, std::string& e) {
                        if (drop_graphs) clear_graphs();
                        sh->prompt.park();
                        size_t free_b = 0, total_b = 0;
                        core::gpu_mem_info(&free_b, &total_b);
                        if (free_b >= want + spare) return true;
                        std::string ue;
                        if (!sh->prompt.unpark(ue)) basalt::log::error("basalt museglimmer", "the prompt path's buffers: %s", ue.c_str());
                        e = "no device memory for the image encoder (" + std::to_string((unsigned long long) (want >> 20)) +
                            " MiB beside the card's " + std::to_string((unsigned long long) (spare >> 20)) + " MiB spare; " +
                            std::to_string((unsigned long long) (free_b >> 20)) + " MiB free with the prompt path's buffers lent)";
                        return false;
                    },
                    [sh] {
                        std::string e;
                        if (!sh->prompt.unpark(e)) {   // no prompt may run without them: the card is out of memory it just had
                            basalt::log::error("basalt museglimmer",
                                               "the prompt path's buffers lent to the image encoder cannot come back: %s", e.c_str());
                            std::abort();
                        }
                    }}, sh->prompt.vision_scratch());
    return {};
}

model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    if (model::Result r = lend_encoder(); !r.ok()) return r;
    std::string err;
    grid = {};
    if (!m_.encoder().encode(data, bytes, rows, n_rows, grid.w, grid.h, err)) return {model::Status::Error, "museglimmer: " + err};
    return {};
}

model::Result Session::encode_images(const std::vector<std::vector<uint8_t>>& files,
                                     const std::function<bool(size_t, model::ImageEncoding&&)>& done) {
    if (model::Result r = lend_encoder(); !r.ok()) return r;
    std::string err;
    const auto put = [&](size_t i, std::vector<float>&& rows, int n, int w, int h) {
        model::ImageEncoding image;
        image.rows = std::move(rows);
        image.n_rows = n;
        image.grid.w = w;
        image.grid.h = h;
        return done(i, std::move(image));
    };
    if (!m_.encoder().encode_images(files, put, err)) return {model::Status::Error, "museglimmer: " + err};
    return {};
}

// A video as MuseGlimmerVideoProcessor reads it: frames sampled at `fps` (at most max_frames, an even count), each resized
// to the video plan as it is decoded, each pair encoded as one group; a group's time is its first frame's.
model::Result Session::encode_video(const std::string& path, double fps, int max_frames,
                                    const std::function<bool(const std::vector<float>& rows, int n)>& group, int& groups,
                                    model::ImageGrid& grid, std::vector<double>& times) {
    if (model::Result r = lend_encoder(); !r.ok()) return r;
    vision::ImageEncoder& enc = m_.encoder();
    const vision::Geometry& vg = enc.geometry();
    basalt::vision::VideoOptions vo;
    const int most = std::min(max_frames, vg.video_max_frames);
    const double rate = vision::sample_rate(fps, vg);
    const int cell = vg.video_cell();
    vo.sample = [&](int64_t total, double src_fps) { return vision::sample_frames(total, src_fps, rate, most); };
    vo.canvas = [&](int w, int h) {
        const vision::ImagePlan p = vision::plan_video(w, h, vg);
        return basalt::vision::Size{p.w(cell), p.h(cell)};
    };
    vo.resize = [](basalt::vision::Image f, basalt::vision::Size to) {
        vision::Rgb r = vision::resize_lanczos({f.w, f.h, std::move(f.rgb)}, to.w, to.h, vision::Lanczos::Pillow);
        return basalt::vision::Image{r.w, r.h, std::move(r.px)};
    };
    vo.max_held_pixels = 1ll << 30;   // twice what 600 frames of the plan's largest size hold
    basalt::vision::Video v;
    std::string err;
    if (!basalt::vision::read_video(path, vo, v, err)) return {model::Status::Error, "museglimmer: " + err};
    const int n = (int) v.indices.size();
    int per = 0;
    if (!enc.encode_frames(v.frames, n, v.canvas.w, v.canvas.h, group, per, err)) return {model::Status::Error, "museglimmer: " + err};
    groups = (n + 1) / 2;
    grid = {v.canvas.w / cell, v.canvas.h / cell};
    times.clear();
    for (int g = 0; g < groups; ++g) times.push_back((double) v.indices[(size_t) (2 * g)] / (v.fps > 0 ? v.fps : 24.0));
    return {};
}

void Session::images_done() { m_.encoder().release(); }

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (stale_ && pos > 0) return stale();
    keep_before(pos);
    if (n_rows < 1) return {model::Status::Error, "museglimmer: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (model::Result b = kv_back(pos + n_rows); !b.ok()) return b;
    m_.encoder().release();   // the prompt path's buffers back, should a request read rows without images_done
    mirrored_ = std::min<int64_t>(mirrored_, pos);
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in
    if (ds_) ds_->rewind(pos);   // discard the previous offer but keep live rows before the picture
    std::string err;
    const int E = g_.n_embd;
    const int grid = prompt_grid(m_.flags().prompt_cache_every);
    for (int t0 = 0; t0 < n_rows;) {   // pieces of the canonical grid, as prefill_chunk reads a prompt
        const int64_t at = pos + t0;
        const int n = (int) std::min<int64_t>(n_rows - t0, (at / grid + 1) * grid - at);
        try {
            if (m_.cut().split()) split_prompt(nullptr, rows + (size_t) t0 * E, n, at, true, false);
            else sh_->prompt.picture(rows + (size_t) t0 * E, n, at, caches_, stream_, -1, adapter_);
            if (ds_) sh_->prompt.draft_commit(*ds_, n, at, stream_);
        } catch (const std::exception& e) {
            return {model::Status::Error, std::string("museglimmer: the picture: ") + e.what()};
        }
        if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
        hist_.insert(hist_.end(), (size_t) n, g_.image_token);
        t0 += n;
    }
    head_rows_ = 0;   // no logits for these rows
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::museglimmer
