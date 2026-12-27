// src/models/mistral5/session_image_group.cpp - adjacent pictures sharing one prompt expert pass.
#include "models/mistral5/session_internal.hpp"

#include "models/mistral5/experts.hpp"
#include "models/mistral5/image_group.hpp"
#include "models/mistral5/prompt.hpp"

#include "basalt/adapter/bank.hpp"
#include "basalt/core/cuda_error.hpp"
#include "basalt/core/expert_tier.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {

// A single card can route short reads to the CPU pool. Keep that choice and its rounding intact.
// On a peer placement, only pictures longer than the active decode window can share a pass.
bool Session::prefill_image_groups() const {
    return !m_.tp2() && m_.experts_off() && m_.tier() && !m_.tier()->peers().empty();
}

model::Result Session::prefill_image_group(const model::PrefillImageSpan* images, int n_images,
                                           const model::PrefillCallbacks& callbacks) {
    ImageGroupPlan plan;
    if (!prefill_image_groups() ||
        !image_group_plan(images, n_images, chunk_from(), m_.slots() == 1, m_.tp2(), m_.vram_loan(),
                          adapter_ == adapter::Bank::kBase, plan))
        return {model::Status::NotImplemented, "mistral5: these pictures use the ordinary prompt path"};
    const int64_t end = images[n_images - 1].pos + images[n_images - 1].n_rows;
    if (stale_ && images[0].pos > 0) return stale();
    if (end > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(end); !b.ok()) return b;

    if (callbacks.stop && callbacks.stop()) return {};
    // The prefix may still owe the last window's recurrent state and draft history. Settle it before opening the
    // prompt buffers. As for a single picture, a failed read leaves the session stale.
    std::string err;
    stale_ = true;
    cells_valid_ = std::min(cells_valid_, images[0].pos);
    if (!settle(images[0].pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(images[0].pos, (int64_t) hist_.size()));
    prompt_->ride(0);
    prompt_->expect(0);
    bool windows = false;
    if (!prompt_->begin(stream_, plan.rows_each, windows, err, false, n_images))
        return {model::Status::Error, "mistral5: " + err};
    if (windows || prompt_->routed() || prompt_->chunk_rows() < plan.rows_each || prompt_->pass_cap() < n_images) {
        // No picture has been fed yet. The prefix now stands exactly at the first picture.
        stale_ = false;
        int done = 0;
        for (int i = 0; i < n_images; ++i) {
            if (callbacks.stop && callbacks.stop()) return {};
            model::PrefillCallbacks cb = callbacks;
            if (callbacks.progress) cb.progress = [&, done](int rows) { callbacks.progress(done + rows); };
            if (callbacks.live) cb.live = [&, done](int rows) { callbacks.live(done + rows); };
            if (model::Result r = prefill_embeddings(images[i].rows, images[i].n_rows, images[i].pos, images[i].grid, cb); !r.ok())
                return r;
            done += images[i].n_rows;
        }
        return {};
    }
    if (callbacks.stop && callbacks.stop()) return {};

    struct StopScope {
        const std::function<bool()>*& p;
        ~StopScope() { p = nullptr; }
    } stop_scope{stop_};
    stop_ = callbacks.stop ? &callbacks.stop : nullptr;
    int rows = plan.rows_total;
    if (!prefill_step(nullptr, nullptr, rows, images[0].pos, windows, err, callbacks, 0, nullptr, images, n_images))
        return {model::Status::Error, "mistral5: " + err};
    if (rows != plan.rows_total) {
        if (callbacks.stop && callbacks.stop()) return {};
        return {model::Status::Error, "mistral5: an image pass ended early"};
    }
    head_rows_ = 0;
    if (const cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess)
        return {model::Status::Error, "mistral5: the pictures failed: " + core::cuda_error_text(e)};
    if (m_.experts()->failed(err)) return {model::Status::Error, err};
    hist_.insert(hist_.end(), (size_t) plan.rows_total, g_.img_token);
    stale_ = false;
    cells_valid_ = end;
    if (callbacks.progress) callbacks.progress(plan.rows_total);
    return {};
}

}  // namespace basalt::models::mistral5
