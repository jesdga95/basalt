// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt: its chunks, a picture's encoding and its rows.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::mistral5 {

// Up to `rows` rows at pos0 through the prompt path (tokens, or picture rows `embeds` on the host), as many as its
// buffers hold, `rows` set to those: the DeltaProduct states kept as they go, the MTP block's caches of the rows whose
// next token is known, the conversation at pos0 + rows.
bool Session::chunk(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, std::string& err) {
    if (!prompt_->begin(stream_, rows, err)) return false;
    rows = std::min(rows, prompt_->chunk_rows());
    Work& w = prompt_->work();
    const int E = g_.n_embd;
    prompt_->stage(tokens, rows, pos0, stream_);
    prompt_->start(stream_);
    try {
        if (embeds) {
            cudaMemcpyAsync(w.hn, embeds, (size_t) rows * E * 4, cudaMemcpyHostToDevice, stream_);
            replicate_streams(w.hn, rows, E, w.streams, stream_);
        } else {
            embed_streams(m_.embedding(), w.io, rows, E, w.streams, stream_);
        }
        body(w, rows, 0, keys_of(pos0 + rows - 1), false);
        if (m_.mtp()) {
            std::vector<int32_t> next((size_t) rows);
            for (int i = 0; i < rows; ++i) next[(size_t) i] = tokens ? tokens[i] : g_.img_token;
            if (pos0 > 0 && mtp_next_ == pos0 - 1) {   // the row before: its state is h_last_
                cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, pos0 - 1, 1, next.data(), ds_.w.hn, err)) return false;
            }
            if (rows > 1 && !mtp_history(w, pos0, rows - 1, next.data() + 1, w.hn, err)) return false;
            cudaMemcpyAsync(h_last_, w.hn + (size_t) (rows - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
            mtp_next_ = pos0 + rows - 1;
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    win_pos_ = pos0 + rows;
    win_rows_ = 0;
    return check(err);
}

// The prompt path's room back to the tier, before windows decode.
bool Session::prompt_end(std::string& err) { return prompt_->end(stream_, err); }

// The rows from which a read runs as a chunk rather than windows: a chunk copies in every expert the card lacks (about
// a second when most are off it, the time of some 300 rows in windows), so with experts off the card from kCopiedFrom.
int Session::chunk_from() const {
    constexpr int kCopiedFrom = 320;
    return m_.experts()->off_card() ? kCopiedFrom : 2 * kRows;
}

// A prompt piece: chunks of up to PromptPath::kMaxChunk rows (the path's buffers sized to the piece, or narrower when
// the card is short), a short tail in windows of kRows rows (each window's rows kept before the next one).
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    std::string err;
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    if (elastic_) {   // the whole prompt's positions backed before its chunks borrow from the tier
        const int64_t need = std::min<int64_t>(m_.context(), r.pos + std::max(r.total_tokens, r.n_tokens));
        if (!prompt_->began() && r.pos == 0) trim_positions(need);
        if (need > backed_ && prompt_->began() && !prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
        if (!ensure_positions(need, err)) return {model::Status::Refused, "mistral5: " + err};
    }
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    int done = 0;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        const int left = r.n_tokens - t0;
        int n = left > chunk_from() ? std::min(PromptPath::kMaxChunk, left) : std::min(kRows, left);
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        const bool ok = n > kRows ? chunk(r.tokens + t0, nullptr, n, at, err) : forward(r.tokens + t0, n, at, 0, nullptr, err);
        if (!ok) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        t0 += n;
        done = t0;
        if (r.progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the prompt failed"};
    if (done == r.n_tokens) stale_ = false;
    return {};
}

// ---- [vision] a picture's block of rows (vision.hpp): its [IMG] rows the encoder's, its breaks and end the tokens' own.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                    model::ImageGrid& grid) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    if (std::string e; !prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    const int E = g_.n_embd;
    std::vector<float> brk((size_t) E), end((size_t) E);
    std::vector<uint16_t> raw((size_t) E);
    for (int t = 0; t < 2; ++t) {
        const int64_t id = t == 0 ? g_.img_break : g_.img_end;
        if (const uint16_t* h = m_.embedding_host()) {
            std::copy(h + (size_t) id * E, h + (size_t) (id + 1) * E, raw.begin());
        } else if (core::device_copy(raw.data(), m_.embedding() + (size_t) id * E, (size_t) E * 2, cudaMemcpyDeviceToHost) !=
                   cudaSuccess) {
            return {model::Status::Error, "mistral5: reading the image tokens' embeddings failed"};
        }
        float* o = t == 0 ? brk.data() : end.data();
        for (int i = 0; i < E; ++i) {
            const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
            std::memcpy(o + i, &u, 4);
        }
    }
    std::string err;
    // the encoder's buffers borrow part of the tier's copies while the picture is read (none is held for it at start)
    core::ExpertTier* tier = m_.tier();
    bool lent = false;
    {
        const uint64_t room = enc.region_bytes() + (64ull << 20);
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        if (tier && free_b < tier->free_floor() + room) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.experts()->prompt_begin(stream_, err) ||
                cudaStreamSynchronize(stream_) != cudaSuccess)
                return {model::Status::Error,
                        "mistral5: " + (err.empty() ? std::string("the session stream failed") : err)};
            tier->settle();
            if (tier->partial_lend() && tier->lend(room)) {
                lent = true;
            } else {
                tier->lend_all();
                lent = true;
            }
            tier->settle();
            if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess)
                return {model::Status::Error, "mistral5: " + err};
        }
    }
    const bool encoded = enc.encode(data, bytes, brk.data(), end.data(), rows, n_rows, err);
    if (lent) {
        std::string e2;
        if (!tier->reclaim(e2, true)) return {model::Status::Error, "mistral5: " + e2};
        tier->grow();
        if (!m_.experts()->prompt_begin(stream_, e2) || cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + e2};
    }
    if (!encoded) return {model::Status::Error, "mistral5: " + err};
    grid = {};
    return {};
}

// The picture's rows read as a prompt's tokens are: chunks, a short block in windows.
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) {
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1) return {model::Status::Error, "mistral5: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    std::string err;
    stale_ = true;
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    if (elastic_ && pos + n_rows > backed_) {
        if (prompt_->began() && !prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
        if (!ensure_positions(pos + n_rows, err)) return {model::Status::Refused, "mistral5: " + err};
    }
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    const int E = g_.n_embd;
    for (int t0 = 0; t0 < n_rows;) {
        const int left = n_rows - t0;
        int n = left > chunk_from() ? std::min(PromptPath::kMaxChunk, left) : std::min(kRows, left);
        if (t0 > 0 && !settle(pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        bool ok;
        if (n > kRows) {
            ok = chunk(nullptr, rows + (size_t) t0 * E, n, pos + t0, err);
        } else {
            ok = cudaMemcpyAsync(w_.hn, rows + (size_t) t0 * E, (size_t) n * E * 4, cudaMemcpyHostToDevice, stream_) == cudaSuccess &&
                 forward(nullptr, n, pos + t0, 0, w_.hn, err);
        }
        if (!ok) return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the picture's rows failed") : err)};
        hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        t0 += n;
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::mistral5
