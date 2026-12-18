// src/models/mistral5/session_batch.cpp - the decode windows of several sessions as one batch: a row a slot, the products
// and the experts reading their weights once for all the rows, each slot's caches and states read and written by its own
// row.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/window_sync.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>

namespace bk = basalt::kernels;

namespace basalt::models::mistral5 {

// The windows reqs[0..n) of the distinct sessions[0..n) (this one first), one row each, as one forward over n rows run on this
// session's scratch and stream. A row's result does not depend on the other rows, so each slot ends as after its own
// decode_window. Windows of more rows, or fewer than two slots, run one after the other.
model::Result Session::decode_batch(model::ModelSession* const* sessions, const model::DecodeRequest* reqs, int n) {
    Session* ss[kBatchRows];
    bool one_row = n >= 2 && n <= kBatchRows && m_.batch() != nullptr && sessions[0] == this;
    for (int i = 0; one_row && i < n; ++i) {
        ss[i] = dynamic_cast<Session*>(sessions[i]);
        one_row = ss[i] != nullptr && &ss[i]->m_ == &m_ && reqs[i].n_tokens == 1;
        for (int j = 0; one_row && j < i; ++j) one_row = ss[j] != ss[i];
    }
    if (!one_row) return model::ModelSession::decode_batch(sessions, reqs, n);

    std::string err;
    int32_t tokens[kBatchRows];
    int64_t pos[kBatchRows];
    Work& bw = m_.batch()->w;
    float* const lg = m_.batch()->logits;
    int64_t last = 0;
    for (int i = 0; i < n; ++i) {
        Session& s = *ss[i];
        const model::DecodeRequest& r = reqs[i];
        if (s.stale_ && r.pos > 0) return stale();
        if (r.pos + 1 > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
        if (!s.prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
        s.stale_ = true;   // until the window is in
        if (!s.settle(r.pos, err) || core::window_sync::host_sync(s.stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the window failed") : err)};
        tokens[i] = r.tokens[0];
        pos[i] = r.pos;
        last = std::max(last, r.pos);
    }

    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err)) return {model::Status::Error, "mistral5: " + err};
    stage_rows(bw, tokens, pos, n, ss);
    const int64_t keys = keys_of(last);
    lookups_ += (int64_t) n * g_.n_used * g_.n_moe;
    const std::vector<uint64_t> key{(uint64_t) keys, (uint64_t) n};   // the slots are in the tables, not in the graph
    bool ok = true;
    const auto run = [&] {
        embed_streams(m_.embedding(), bw.io, n, g_.n_embd, bw.streams, stream_);
        in_batch_ = true;
        try {
            body(bw, n, n, keys, false, ss);
        } catch (...) {
            in_batch_ = false;
            throw;
        }
        in_batch_ = false;
    };
    try {
        auto it = batch_graphs_.find(key);
        if (it != batch_graphs_.end()) {
            ok = it->second.launch(stream_, err);
        } else if (batch_direct_.insert(key).second || batch_nocapture_.count(key) != 0) {   // a slot set's first window runs direct, as does a key whose graph did not fit
            run();
        } else {
            if (batch_graphs_.size() >= 64) batch_graphs_.clear();
            core::CapturedGraph gr;
            ok = gr.begin(stream_, err);
            if (ok) {
                run();
                ok = gr.end(stream_, err) && gr.launch(stream_, err);
            }
            if (ok) {
                batch_graphs_.emplace(key, std::move(gr));
            } else if (gr.status() == cudaErrorMemoryAllocation) {
                // The graph did not fit in device memory. The capture only recorded the window, so nothing ran: free this
                // session's other graphs, clear the error the instantiate left, run the window uncaptured and keep this key so.
                cudaGetLastError();
                err.clear();
                batch_graphs_.clear();
                batch_nocapture_.insert(key);
                run();
                ok = true;
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    ex->issue_copies();
    ex->end_window(n, stream_);
    if (!ok || !check(err) || ex->failed(err)) return {model::Status::Error, "mistral5: " + err};

    // each slot's row of the window: its state for the drafter, its logits, its pick
    const size_t V = (size_t) g_.n_vocab;
    bool want[kBatchRows];
    // One call draws every slot's pick when each slot wants one, samples a list past the narrow path, and all draw the same
    // way but for their seed and draw index (each slot's pick is then the one its own call makes, bit for bit); else each
    // slot draws on its own.
    bk::SamplerParams shared;
    bk::SamplerParams own[kBatchRows];
    bool one_call = n >= 2;
    for (int i = 0; one_call && i < n; ++i) {
        const model::DecodeRequest& r = reqs[i];
        one_call = (r.row_tokens || r.next_token || r.logits) && r.sampling != nullptr &&
                   (r.history == nullptr || r.history_len <= 0);
        if (!one_call) break;
        own[i] = *r.sampling;
        own[i].logit_bias = ss[i]->draws_.bias();
        one_call = bk::sampler_rows_batchable(own[i]) && bk::sampler_list_len(own[i].top_k, g_.n_vocab) > bk::kSamplerNarrowMax &&
                   (i == 0 || bk::sampler_rows_share(own[0], own[i]));
    }
    for (int i = 0; i < n; ++i) {
        Session& s = *ss[i];
        const model::DecodeRequest& r = reqs[i];
        cudaMemcpyAsync(s.tap_, bw.hn + (size_t) i * g_.n_embd, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        want[i] = r.row_tokens || r.next_token || r.logits;
        if (!want[i]) continue;
        cudaMemcpyAsync(s.logits_, lg + (size_t) i * V, V * 4, cudaMemcpyDeviceToDevice, stream_);
        if (one_call) continue;
        if (!s.draw(r, 0, 1, err, stream_)) return {model::Status::Error, "mistral5: " + err};
    }
    BatchScratch& bs = *m_.batch();
    if (one_call) {
        uint64_t ids[2 * kBatchRows] = {};
        for (int i = 0; i < n; ++i) {
            ids[i] = own[i].seed;
            ids[kBatchRows + i] = own[i].counter;
            ss[i]->history_len_ = 0;   // as draw() leaves it with no history
            ss[i]->sampling_ = own[i];
        }
        shared = own[0];
        shared.row_seeds = bs.draw_ids;
        shared.row_counters = bs.draw_ids + kBatchRows;
        if (cudaMemcpyAsync(bs.draw_ids, ids, 2 * kBatchRows * 8, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            return {model::Status::Error, "mistral5: the pick failed"};
        }
        bk::sample_tokens(lg, n, g_.n_vocab, nullptr, 0, shared, bs.picks, stream_);
        if (cudaMemcpyAsync(bs.picks_h, bs.picks, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: the pick failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the pick failed"};
    if (one_call)
        for (int i = 0; i < n; ++i) ss[i]->pick_h_[0] = bs.picks_h[i];
    for (int i = 0; i < n; ++i) {
        Session& s = *ss[i];
        const model::DecodeRequest& r = reqs[i];
        s.hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) s.hist_.size()));
        s.hist_.push_back(tokens[i]);
        s.head_rows_ = want[i] ? 1 : 0;
        s.win_pos_ = r.pos;   // the state is already past the row: the next window's settle moves the drafter on
        s.win_rows_ = 1;
        s.win_in_place_ = true;
        s.win_tok_.assign(1, tokens[i]);
        if (!want[i]) continue;
        if (r.row_tokens) r.row_tokens[0] = s.pick_h_[0];
        if (r.next_token) *r.next_token = s.pick_h_[0];
        if (r.logits &&
            core::device_copy(r.logits, s.logits_, V * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    for (int i = 0; i < n; ++i) ss[i]->stale_ = false;
    return {};
}

}  // namespace basalt::models::mistral5
