// src/models/gemma4/session_decode.cpp - a Gemma 4 session's decode windows (its own and a batch's), the sampling calls
// on a window's rows, and the assistant drafter's drafts.
#include "models/gemma4/session_internal.hpp"

#include "basalt/core/capture_or_direct.hpp"
#include "basalt/core/load_progress.hpp"

namespace basalt::models::gemma4 {

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "gemma4: an empty window"};
    if (m_.split()) set_card(0);
    if (r.pos < 0 || r.pos > cells_valid_) return {model::Status::Error, "gemma4: the window starts past valid cells"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "gemma4: the window runs past the context"};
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
        if (!forward(r.tokens + t0, n, r.pos + t0, head, err)) return {model::Status::Error, "gemma4: " + err};
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
        head_rows_ = head;
        win_pos_ = r.pos + t0;
        win_rows_ = n;
        if (!want) {
            if (TierExperts* ex = m_.experts(); ex && ex->off_card() && !last && core::window_sync::host_sync(stream_) != cudaSuccess)
                return {model::Status::Error, "gemma4: the window failed"};
            continue;
        }
        err.clear();
        const int32_t* p = draw(r, t0, head, err, stream_);
        if (!p) return {model::Status::Error, model::pick_failure_message("gemma4", nullptr, err)};
        if (const cudaError_t se = core::window_sync::host_sync(stream_); se != cudaSuccess)
            return {model::Status::Error, model::pick_failure_message("gemma4", "host sync", {}, cudaGetErrorString(se))};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "gemma4: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the window failed"};
    cells_valid_ = r.pos + r.n_tokens;
    stale_ = false;
    return {};
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (m_.split()) set_card(0);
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
    if (m_.split()) {
        for (int c = 0; c < 2; ++c) {
            set_card(c);
            if (TierExperts* ex = m_.experts(c); ex && !ex->begin_window(stream_, err)) {
                for (int a = 0; a < c; ++a) { set_card(a); if (TierExperts* opened = m_.experts(a)) opened->abort_window(); }
                set_card(0);
                return false;
            }
        }
        set_card(0);
    } else if (TierExperts* ex = m_.experts(); ex && !ex->begin_window(v.stream, err)) return false;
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

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    if (m_.split()) set_card(0);
    view_ = &v;
    const int64_t keys = full_keys_of(v.w.max_pos);
    bool ok = true;
    if (m_.split()) {
        lookups_ += (int64_t) v.w.rows * g_.n_used * g_.n_layers;
        ok = split_body(v.w.rows, v.w.rows, keys, sh_->blog, err);
    } else body(v.w.rows, v.w.rows, keys, sh_->blog, nullptr);
    view_ = nullptr;
    return ok;
}

bool Session::batch_end(std::optional<cudaError_t> synced) {
    const bool ok = synced == cudaSuccess;
    bool good = ok;
    if (m_.split()) {
        // Check both cards before committing anything: a failure on the second card (or in its
        // experts) must leave every participant stale, not valid up to a window that failed.
        std::string err;
        for (int c = 0; c < 2; ++c) {
            set_card(c);
            if (!ok) {
                if (TierExperts* ex = m_.experts(c)) ex->abort_window();
                cudaStreamSynchronize(stream_);
            } else {
                if (cudaStreamSynchronize(stream_) != cudaSuccess) good = false;
                if (TierExperts* ex = m_.experts(c); ex && ex->failed(err)) good = false;
            }
        }
        set_card(0);
    }
    for (const auto& [s, end] : batch_cells_) {
        if (good) s->cells_valid_ = end;
        s->stale_ = !good;
    }
    batch_cells_.clear();
    return good;
}

void Session::batch_take(const model::BatchView& v, int i) {
    if (i == 0) {
        if (m_.split()) {
            for (int c = 0; c < 2; ++c) { set_card(c); if (TierExperts* ex = m_.experts(c)) { ex->issue_copies(); ex->end_window(v.w.rows, stream_); } }
            set_card(0);
        } else if (TierExperts* ex = m_.experts()) { ex->issue_copies(); ex->end_window(v.w.rows, v.stream); }
    }
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int h = v.head[i];
    const int64_t V = g_.n_vocab;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    head_rows_ = h;
    win_pos_ = r.pos;
    win_rows_ = r.n_tokens;
    if (tap_ && !m_.split())
        cudaMemcpyAsync(tap_, sh_->xn + (size_t) sg.row0 * g_.n_embd, (size_t) sg.rows * g_.n_embd * 4, cudaMemcpyDeviceToDevice,
                        v.stream);
    if (h == 0) return;
    cudaMemcpyAsync(logits_, sh_->blog + (size_t) (sg.row0 + sg.rows - h) * V, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

model::Result Session::set_logit_bias(const float* bias) {
    if (m_.split()) set_card(0);
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "gemma4: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (m_.split()) set_card(0);
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "gemma4: the row is not in the last window"};
    int32_t t = 0;
    if (!draws_.redraw(head_rows(), row, sampling_, allow_mask, bias, false, pick_ + 24, &t, e))
        return {model::Status::Error, "gemma4: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (m_.split()) set_card(0);
    if (row0 < 0 || n < 1 || row0 + n > head_rows_) return {model::Status::Error, "gemma4: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    if (draws_.logprobs(head_rows(), row0, n, picks, top, lp_, d_out, pick_ + 16, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "gemma4: the log probabilities failed"};
    return {};
}

// the KV format and the experts' placement (a community row reads both); a dense model has no expert to spill
std::string Session::info_words() const {
    const std::string kv = m_.kv_type() == KvType::F4 ? "kv=nvfp4" : m_.kv_type() == KvType::F8 ? "kv=fp8" : "kv=fp16";
    const std::string room = m_.elastic_room_bytes() > 0
        ? " " + core::kv_room_word(core::LoadProgress::cuda(m_.device()), m_.elastic_room_bytes(), m_.elastic_room_tokens()) : std::string();
    if (m_.split() && m_.tier()) {
        const std::array<core::ExpertTier*, 2> tiers{m_.tier(0), m_.tier(1)};
        return core::tier_info_words(tiers, kv) + room;
    }
    core::ExpertTier* t = m_.tier();
    return (t ? "expert_slots=" + std::to_string(t->gpu_slots()) + " expert_slots_primary=" + std::to_string(t->slots()) +
                    " ram_experts_mib=" + std::to_string(t->ram_bytes() >> 20) + " " + kv + " " + program::spill_words(t->spill())
              : kv + " gpu_weight_bytes=" + std::to_string(m_.weight_bytes() + m_.gpu_embedding_bytes()) +
                    " host_weight_bytes=0 host_embedding_bytes=" + std::to_string(m_.embedding_in_ram() ? m_.embedding_bytes() : 0) + " " +
                    program::spill_words({})) +
           room;   // dense: the weights on the card and the embedding in RAM, as the dense stack reports
}

// Each dense layer's projection bytes on its owning card. Routed packs report their expert map instead.
bool Session::weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const std::vector<uint64_t>& bytes = m_.layer_bytes();
    if (m_.tier() != nullptr || bytes.empty()) return false;
    total = 0;
    for (const uint64_t b : bytes) total += (int64_t) b;
    std::vector<uint8_t> home(bytes.size(), (uint8_t) core::ExpertHome::Vram);
    if (m_.split() && !m_.split_on_one_card())
        std::fill(home.begin() + m_.cut(), home.end(), (uint8_t) core::ExpertHome::Peer);
    core::weight_map_build(bytes, home, homes, routed);
    return true;
}

// SLEEP / WAKE: every weight stays on the card, so the session has nothing to lend: ok, no slots, SLEEP goes on to the
// driver, and the off-card doorbell threads park while asleep. Drain the streams before returning control to it; a split
// drains both cards'.
model::Result Session::set_low_memory(bool low, int64_t&) {
    for (int c = 0; c < (m_.split() ? 2 : 1); ++c)
        if (TierExperts* ex = m_.experts(c); ex && !low) ex->set_parked(false);
    const core::OnDevice main(m_.card_device(0));
    const cudaError_t head = cudaStreamSynchronize(main_stream_);
    cudaError_t body = cudaSuccess;
    if (m_.split()) {
        const core::OnDevice second(m_.card_device(1));
        body = cudaStreamSynchronize(second_stream_);
    }
    for (int c = 0; c < (m_.split() ? 2 : 1); ++c)
        if (TierExperts* ex = m_.experts(c); ex && low) ex->set_parked(true);
    if (head != cudaSuccess || body != cudaSuccess) return {model::Status::Error, "gemma4: the session stream failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (m_.split()) set_card(0);
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "gemma4: no logits for that row"};
    if (core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "gemma4: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    if (n < 0 || n > m_.context() || (n > 0 && !tokens)) return {model::Status::Error, "gemma4: invalid history"};
    if (n == 0) hist_.clear();
    else hist_.assign(tokens, tokens + n);
    cells_valid_ = std::min(cells_valid_, n);
    return {};
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (m_.split()) set_card(0);
    ds_.pending = 0;
    if (!m_.drafter()) return {model::Status::NotImplemented, "gemma4: the pack has no drafter"};
    n = std::min(n, kRows - 1);
    if (n < 1 || pos < 1 || pos - 1 < win_pos_ || pos - 1 >= win_pos_ + win_rows_) return {};   // no state for the row before
    std::optional<core::OnDevice> device;
    cudaStream_t st = stream_;
    if (m_.split()) {
        device.emplace(m_.card_device(1));
        set_card(1);
        st = second_stream_;
    }
    struct Restore {
        Session& s;
        bool split;
        ~Restore() { if (split) s.set_card(0); }
    } restore{*this, m_.split()};
    ds_.io_h[0] = (int32_t) pos;
    ds_.io_h[1] = (int32_t) pos - 1;
    ds_.io_h[2] = anchor;
    cudaMemcpyAsync(ds_.io, ds_.io_h, 3 * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(ds_.in + g_.n_embd, tap_ + (size_t) (pos - 1 - win_pos_) * g_.n_embd, (size_t) g_.n_embd * 4,
                    cudaMemcpyDeviceToDevice, st);
    std::string err;
    try {
        auto it = ds_.graphs.find(n);
        if (it != ds_.graphs.end()) {
            if (!it->second.launch(st, err)) return {model::Status::Error, "gemma4: the drafter: " + err};
        } else if (ds_.direct.insert(n).second || ds_.nocapture.count(n) != 0) {
            draft_chain(n);
        } else {
            core::CapturedGraph gr;
            const core::CaptureRun ran = core::capture_or_direct(gr, st, [&] { draft_chain(n); },
                                                                 [&](std::string& e) { return core::capture_dropped(st, e); }, err);
            if (ran == core::CaptureRun::Failed) return {model::Status::Error, "gemma4: the drafter: " + err};
            if (ran == core::CaptureRun::Captured) ds_.graphs.emplace(n, std::move(gr));
            else ds_.nocapture.insert(n), note_no_graph();
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("gemma4: the drafter: ") + e.what()};
    }
    cudaMemcpyAsync(ds_.io_h + 3, ds_.io + 3, (size_t) n * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(ds_.lp_h, ds_.lp, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, st);
    ds_.pending = n;
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!m_.drafter()) return {model::Status::NotImplemented, "gemma4: the pack has no drafter"};
    if (ds_.pending == 0) return {};
    if (m_.split()) set_card(0);
    std::optional<core::OnDevice> device;
    if (m_.split()) device.emplace(m_.card_device(1));
    const cudaStream_t st = m_.split() ? second_stream_ : stream_;
    if (cudaStreamSynchronize(st) != cudaSuccess) return {model::Status::Error, "gemma4: the drafter failed"};
    n = std::min(ds_.pending, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ds_.io_h[3 + i];
        conf[i] = std::exp(ds_.lp_h[(size_t) i * bk::kLogprobStride]);
    }
    ds_.pending = 0;
    return {};
}

}  // namespace basalt::models::gemma4
