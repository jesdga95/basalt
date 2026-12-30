// src/models/deepseek41/session_dspine2.cpp - Session's side of the DSpine2 drafter: its rows (the aux taps, the output
// matrix's input, layer 32's and 36's ids), their commits and the drafts.
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

bool Session::init_dspine2(std::string& err) {
    drafter_card_ = 0;
    drafter_dev_ = m_.card_device(0);
    core::OnDevice here(drafter_dev_);
    dspine2_ = m_.shared_dspine2().lock();
    if (!dspine2_) {
        dspine2_ = Dspine2Drafter::create(m_, drafter_dev_, m_.sessions(), err);
        if (!dspine2_) return false;
        m_.shared_dspine2() = dspine2_;
        basalt::log::info("basalt deepseek41", "DSpine2 drafter on GPU %d: %.2f GiB, %d experts per stage, windows of at most %d tokens (--spec 0: off)",
                          drafter_dev_, (double) dspine2_->device_bytes() / (1ull << 30), dspine2_->experts(), max_window());
    }
    dwin_ = dspine2_->open_window();
    if (dwin_ < 0) {
        err = "deepseek41: more sessions than the drafter has windows";
        return false;
    }
    return true;
}

// The mean over the four hyper-connection streams of a target layer's input, as DSpark's taps, four layers a row.
void Session::dspine2_tap(int il, const float* x, int T, float* aux, void* stream) {
    const int slot = dspine2_->feature_slot(il);
    if (slot >= 0) dspark_hc_mean(x, T, (int) g_.n_embd, aux + (size_t) slot * g_.n_embd, dspine2_->feature_floats(), stream);
}

// Layer 32's ids are gone once layer 36 writes its own, so both are copied as their layer ends.
bool Session::dspine2_ids(int il, const int32_t* rows, int T, void* stream) {
    for (int k = 0; k < 2; ++k) {
        if (il != kDspine2IndexLayers[k]) continue;
        if (!rows) return fail("deepseek41: DSpine2: layer " + std::to_string(il) + " left no index rows");
        DS_CUDA(cudaMemcpyAsync(d2_idx_[k], rows, (size_t) T * kTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                                (cudaStream_t) stream));
    }
    return true;
}

// A prompt chunk's last rows (Prefill::tail_rows, those that reach the head) become the drafter's.
void Session::dspine2_prompt_taps() {
    prefill_->layer_tap = [this](int il, const float* x, int T, void* st) {
        const int q = prefill_->tail_rows;
        if (q > 0) dspine2_tap(il, x + (size_t) (T - q) * kHcMult * g_.n_embd, q, dfeat_, st);
    };
    prefill_->index_tap = [this](int il, int T, void* st) {
        const int32_t* ids = op_[0]->batch_index_rows();
        return dspine2_ids(il, ids ? ids + (size_t) (T - 1) * kTopK : nullptr, 1, st);
    };
    prefill_->tail_tap = [this](const float* h, int q, void* st) {
        DS_CUDA(cudaMemcpyAsync(d2_hl40_, h, (size_t) q * g_.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, (cudaStream_t) st));
        return true;
    };
    prefill_->chunk_done = [this](int T, int64_t pos0, std::string& err) {
        const int q = prefill_->tail_rows;
        feat_pos0_ = pos0 + T - q;
        feat_n_ = q;
        d2_idx_row_ = q - 1;   // index_tap kept the last row's ids
        return flush_features(pos0 + T, err);
    };
}

bool Session::dspine2_flush(int64_t upto, std::string& err) {
    const int n = feat_n_;
    feat_n_ = 0;
    Dspine2StepInput in;
    if (!dspine2_take(in, dwin_, feat_pos0_, n, upto, d2_idx_row_, dfeat_, d2_hl40_, d2_idx_[0], d2_idx_[1], stream_))
        return true;
    return dspine2_->commit_rows(in, err);
}

Dspine2DraftContext Session::dspine2_context() const {
    const LayerOps& ops = *op_[0];
    Dspine2DraftContext c;
    for (int s = 0; s < 3; ++s) c.win_ring[s] = ops.window_rows(kDspine2WindowLayers[s]);
    c.win_cap = kWindowSlots;
    c.glob_kv = ops.compressed_rows(kDspine2GlobalLayer);
    c.glob_cap = ops.compressed_capacity(kDspine2GlobalLayer);
    return c;
}

// The request's own filters and seed; the proposal's temperature is sharpened (dspine2_draft_temp).
bool Session::dspine2_draw(int64_t pos, DsparkDrawMeta& dm) const {
    if (!has_sampling_ || sampling_.greedy || sampling_.temperature <= 0.0f || !sampling_.draw_drafts) return false;
    dm.pos = pos;
    dm.seed = sampling_.seed;
    dm.top_k = sampling_.top_k;
    dm.min_keep = sampling_.min_keep;
    dm.temperature = dspine2_draft_temp(sampling_.temperature);
    dm.top_p = sampling_.top_p;
    dm.min_p = sampling_.min_p;
    return true;
}

// The session's part of a draft: its accepted rows go to the drafter, and `it` asks for the block after `anchor`.
bool Session::dspine2_item(int32_t anchor, int64_t pos, int n, DsparkDrawMeta& dm, DsparkBatchItem& it, std::string& err) {
    holding_ = false;
    last_drawn_.drawn = false;
    const int cap = std::min(max_window() - 1, dspine2_->max_block_drafts());
    if (cap < 1) {
        err = "deepseek41: drafting requires a decode window of at least 2";
        return false;
    }
    it.window = dwin_;
    it.anchor = anchor;
    it.pos = pos;
    it.n_out = dspine2_n_out(n, cap);
    it.draw = dspine2_draw(pos, dm) ? &dm : nullptr;
    return flush_features(pos, err);
}

model::Result Session::dspine2_draft_begin(int32_t anchor, int64_t pos, int n) {
    DsparkDrawMeta dm;
    DsparkBatchItem it;
    std::string err;
    if (!dspine2_item(anchor, pos, n, dm, it, err) ||
        !dspine2_->draft_begin(dwin_, anchor, pos, it.n_out, dspine2_context(), err, it.draw))
        return {model::Status::Error, err};
    op_[0]->commit_window(pos, stream_);
    op_[0]->end_window();
    prepare_row0(anchor, pos);
    return {};
}

model::Result Session::dspine2_draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                                           const int* n, int count) {
    std::vector<Session*> ss((size_t) count);
    std::vector<DsparkBatchItem> items((size_t) count);
    std::vector<DsparkDrawMeta> dms((size_t) count);
    std::vector<Dspine2DraftContext> ctxs((size_t) count);
    std::vector<DsparkDraft> drafts((size_t) count);
    std::string err;
    for (size_t i = 0; i < ss.size(); ++i) {
        ss[i] = dynamic_cast<Session*>(peers[i]);
        if (ss[i] == nullptr || ss[i]->dspine2_ != dspine2_)
            return {model::Status::Error, "deepseek41: a draft batch of sessions of another model"};
        if (!ss[i]->dspine2_item(anchors[i], pos[i], n[i], dms[i], items[i], err)) return {model::Status::Error, err};
        ctxs[i] = ss[i]->dspine2_context();
    }
    for (size_t i = 0; i < ss.size(); ++i) {
        ss[i]->op_[0]->commit_window(pos[i], ss[i]->stream_);
        ss[i]->op_[0]->end_window();
        ss[i]->prepare_row0(anchors[i], pos[i]);
    }
    if (!dspine2_->draft_batch(items.data(), ctxs.data(), count, drafts.data(), err)) return {model::Status::Error, err};
    for (size_t i = 0; i < ss.size(); ++i) {
        ss[i]->held_ = drafts[i];
        ss[i]->holding_ = true;
    }
    return {};
}

}  // namespace basalt::models::deepseek41
