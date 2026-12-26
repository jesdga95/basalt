// src/models/dory2/session.cpp - one conversation of a Dory2Model: the logits, bias and pick buffers, and
// the passes that run through the model's caches.
//
// The GDP state moves forward only: a pass starts at position 0 or at the position the running state stands at. A failed
// pass leaves the state unknown until a checkpoint is restored or a new conversation starts.
#include "models/dory2/session.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/logprobs.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::dory2 {

namespace {
constexpr int kCellFormat = 0x4432;   // a conversation image of this model's cells: K rows, then V rows, fp16

model::Result fail(model::Status s, const std::string& e) {
    return {s, e.rfind("dory2: ", 0) == 0 ? e : "dory2: " + e};
}
}  // namespace

Dory2Session::~Dory2Session() {
    cudaFree(logits_);
    cudaFree(lp_);
    cudaFree(bias_);
    cudaFree(row_bias_);
    cudaFree(mask_);
    cudaFree(pick_);
    cudaFree(history_);
    cudaFree(draft_logits_);
    cudaFree(draft_pick_);
    cudaFree(draft_prob_);
}

model::Result Dory2Session::open() {
    const size_t v = (size_t) m_.geo().n_vocab;
    if (cudaMalloc((void**) &logits_, kWindowRows * v * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &bias_, v * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &row_bias_, v * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &mask_, (v + 31) / 32 * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc((void**) &pick_, kWindowRows * sizeof(int32_t)) != cudaSuccess)
        return {model::Status::Error, "dory2: out of device memory for the logits, bias and pick buffers"};
    if (cudaMalloc((void**) &lp_, logprobs_floats(m_.geo().n_vocab) * sizeof(float)) != cudaSuccess)
        return {model::Status::Error, "dory2: out of device memory for the logprobs"};
    if (m_.loop_draft() > 0 &&
        (cudaMalloc((void**) &draft_logits_, v * sizeof(float)) != cudaSuccess ||
         cudaMalloc((void**) &draft_pick_, sizeof(int32_t)) != cudaSuccess ||
         cudaMalloc((void**) &draft_prob_, sizeof(float)) != cudaSuccess))
        return {model::Status::Error, "dory2: out of device memory for the draft buffers"};
    return {};
}

std::string Dory2Session::refuse(int64_t pos, int n) const {
    if (n < 1 || n > kMaxRows)
        return "dory2: a pass of " + std::to_string(n) + " rows; it takes 1 to " + std::to_string(kMaxRows);
    if (pos < 0 || pos + n > m_.context())
        return "dory2: rows " + std::to_string(pos) + ".." + std::to_string(pos + n) + " run past the context of " +
               std::to_string(m_.context());
    if (pos != 0 && pos != state_pos_)
        return "dory2: a pass at position " + std::to_string(pos) + ", but the running state stands at " +
               std::to_string(state_pos_) + " (only position 0 or that one continues)";
    return {};
}

model::Result Dory2Session::set_logit_bias(const float* bias) {
    bias_on_ = bias != nullptr;
    if (!bias_on_) return {};
    const size_t bytes = (size_t) m_.geo().n_vocab * sizeof(float);
    if (cudaMemcpyAsync(bias_, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "dory2: the logit bias upload failed"};
    return {};
}

model::Result Dory2Session::draw(const kernels::SamplerParams& sp, int row, int rows, int32_t* out) {
    if (model::Result r = start_draw(sp, row, rows, out); !r.ok()) return r;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "dory2: the pick failed"};
    return {};
}

model::Result Dory2Session::start_draw(const kernels::SamplerParams& sp, int row, int rows, int32_t* out) {
    const int v = m_.geo().n_vocab;
    const bool wide = !sp.greedy && sp.temperature > 0.0f && kernels::sampler_list_len(sp.top_k, v) > kernels::kSamplerNarrowMax;
    if (wide && !kernels::sampler_wide_reserve(v, stream_))
        return {model::Status::Error, "dory2: out of device memory for the sampler's sorted list"};
    const int32_t* hist = history_len_ > 0 ? history_ + (size_t) row * history_len_ : nullptr;
    kernels::sample_tokens(logits_ + (size_t) row * v, rows, v, hist, history_len_, sp, pick_, stream_);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(out, pick_, (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
        return {model::Status::Error, "dory2: the pick failed"};
    return {};
}

int Dory2Session::max_lookup_window() const {
    return std::min<int>(kWindowRows, (int) std::min<int64_t>(kMaxRows, m_.context()));   // never more than the scratch's rows
}

model::Result Dory2Session::settle(int64_t pos) {
    if (win_rows_ == 0) return {};
    if (pos == 0 || pos == win_pos_) {   // a new conversation, or the window's own start: nothing of it is kept
        win_rows_ = 0;
        return {};
    }
    const int64_t kept = pos - win_pos_;
    if (kept < 1 || kept > win_rows_) return {};   // refuse() reports a position the window cannot reach
    std::string err;
    const bool ok = m_.forward().commit(cache_, (int) kept, stream_, err);
    win_rows_ = 0;
    if (!ok) {
        state_pos_ = -1;
        return fail(model::Status::Error, err);
    }
    state_pos_ = pos;
    cells_valid_ = pos;
    return {};
}

model::Result Dory2Session::decode_kept(model::ModelSession* const* sessions, const int* kept, int n) {
    std::vector<Lane> lanes;   // the batch pass's windows commit together
    std::vector<int> keep;
    std::vector<Dory2Session*> of;
    for (int i = 0; i < n; ++i) {
        Dory2Session* s = dynamic_cast<Dory2Session*>(sessions[i]);
        if (!s || &s->m_ != &m_) return fail(model::Status::Error, "the rows of a session of another model");
        if (s->win_rows_ == 0) continue;
        const int k = std::clamp(kept[i], 0, s->win_rows_);
        if (s->win_first_ < 0 || k == 0) {
            if (model::Result r = s->settle(s->win_pos_ + k); !r.ok()) return r;
            continue;
        }
        lanes.push_back({&s->cache_, s->win_first_, s->win_rows_, s->win_pos_});
        keep.push_back(k);
        of.push_back(s);
    }
    if (lanes.empty()) return {};
    std::string err;
    const bool ok = m_.forward().commit_lanes(lanes.data(), keep.data(), (int) lanes.size(), stream_, err);
    for (size_t i = 0; i < of.size(); ++i) {
        of[i]->win_rows_ = 0;
        of[i]->state_pos_ = ok ? of[i]->win_pos_ + keep[i] : -1;
        if (ok) of[i]->cells_valid_ = of[i]->state_pos_;
    }
    return ok ? model::Result{} : fail(model::Status::Error, err);
}

model::Result Dory2Session::take_sampling(const model::DecodeRequest& r) {
    const int n = r.n_tokens;
    sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!r.sampling) sampling_.greedy = true;
    history_len_ = 0;
    if (sampling_.penalty_last_n > 0) {
        const size_t cap = (size_t) n * (size_t) r.history_len;   // one row of history per token row
        if ((int) cap > history_cap_) {
            cudaFree(history_);
            history_ = nullptr;
            history_cap_ = 0;
            if (cudaMalloc((void**) &history_, cap * sizeof(int32_t)) != cudaSuccess)
                return {model::Status::Error, "dory2: out of device memory for the penalties' history"};
            history_cap_ = (int) cap;
        }
        if (cudaMemcpyAsync(history_, r.history, cap * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "dory2: the history upload failed"};
        history_len_ = r.history_len;
    }
    return {};
}

model::Result Dory2Session::decode_window(const model::DecodeRequest& r) {
    const int n = r.n_tokens;
    if (n < 1 || n > kWindowRows)
        return {model::Status::Refused,
                "dory2: a decode window is 1 to " + std::to_string(kWindowRows) + " rows, got " + std::to_string(n)};
    if (r.sampling && r.sampling->penalty_last_n > 0 && (!r.history || r.history_len <= 0))
        return {model::Status::Refused, "dory2: repetition penalties need the window's token history"};
    if (model::Result s = settle(r.pos); !s.ok()) return s;
    if (std::string e = refuse(r.pos, n); !e.empty()) return {model::Status::Refused, e};

    state_pos_ = -1;
    cells_valid_ = std::min(cells_valid_, r.pos);
    have_logits_ = false;
    win_rows_ = 0;
    std::string err;
    if (n == 1) {
        if (!m_.forward().run(cache_, r.tokens, 1, r.pos, logits_, false, stream_, err))
            return fail(model::Status::Error, err);
        cells_valid_ = r.pos + 1;
        state_pos_ = r.pos + 1;
    } else {
        // the rows' products wait for settle; the state stands at the window's start until then
        if (!m_.forward().window(cache_, r.tokens, n, r.pos, logits_, stream_, err)) return fail(model::Status::Error, err);
        win_pos_ = r.pos;
        win_rows_ = n;
        win_first_ = -1;
        state_pos_ = r.pos;
    }
    last_rows_ = n;
    have_logits_ = true;
    if (model::Result t = take_sampling(r); !t.ok()) return t;

    kernels::SamplerParams sp = sampling_;
    sp.logit_bias = bias_on_ ? bias_ : nullptr;
    int32_t picks[kWindowRows] = {};
    if (model::Result d = draw(sp, 0, n, picks); !d.ok()) return d;
    if (r.row_tokens) std::copy(picks, picks + n, r.row_tokens);
    if (r.next_token) *r.next_token = picks[n - 1];
    const size_t vbytes = (size_t) m_.geo().n_vocab * sizeof(float);
    const float* last = logits_ + (size_t) (n - 1) * m_.geo().n_vocab;
    if (r.logits && cudaMemcpyAsync(r.logits, last, vbytes, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
        return {model::Status::Error, "dory2: the logits copy failed"};
    if (r.logits && cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "dory2: the logits copy failed"};
    return {};
}

model::Result Dory2Session::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Refused, "dory2: an empty prompt chunk"};
    if (r.images || r.n_images > 0) return {model::Status::Refused, "dory2: image spans are not supported"};
    if (r.pos < 0 || r.pos + r.n_tokens > m_.context())
        return {model::Status::Refused, "dory2: a prompt part of " + std::to_string(r.n_tokens) + " tokens at " +
                                            std::to_string(r.pos) + " runs past the context"};
    if (model::Result s = settle(r.pos); !s.ok()) return s;
    for (int done = 0; done < r.n_tokens; done += kMaxRows) {
        const int piece = std::min(kMaxRows, r.n_tokens - done);
        const int64_t at = r.pos + done;
        if (std::string e = refuse(at, piece); !e.empty()) return {model::Status::Refused, e};
        win_rows_ = 0;
        state_pos_ = -1;
        cells_valid_ = std::min(cells_valid_, at);
        have_logits_ = false;
        std::string err;
        if (!m_.forward().run(cache_, r.tokens + done, piece, at, nullptr, false, stream_, err))
            return fail(model::Status::Error, err);
        cells_valid_ = at + piece;
        state_pos_ = at + piece;
        if (r.progress) r.progress(done + piece);
        if (r.stop && r.stop()) break;
    }
    return {};
}

model::Result Dory2Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (!have_logits_) return {model::Status::Error, "dory2: no window has run, so there is nothing to draw again"};
    if (row < 0 || row >= last_rows_)
        return {model::Status::Refused,
                "dory2: row " + std::to_string(row) + " has no logits; the last window has " + std::to_string(last_rows_)};
    const size_t v = (size_t) m_.geo().n_vocab;
    const size_t words = (v + 31) / 32;
    if (allow_mask &&
        cudaMemcpyAsync(mask_, allow_mask, words * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "dory2: the grammar mask upload failed"};
    if (bias && cudaMemcpyAsync(row_bias_, bias, v * sizeof(float), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "dory2: the resample bias upload failed"};

    // The window's chain again: its settings and draw counter, with the mask and bias given here.
    kernels::SamplerParams sp = sampling_;
    sp.allow_mask = allow_mask ? mask_ : nullptr;
    sp.logit_bias = bias ? row_bias_ : (bias_on_ ? bias_ : nullptr);
    sp.counter += (uint64_t) row;   // the draw index of the row
    return draw(sp, row, 1, &token);
}

model::Result Dory2Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n <= 0 || row0 + n > last_rows_)
        return {model::Status::Refused,
                "dory2: rows " + std::to_string(row0) + ".." + std::to_string(row0 + n) +
                    " have no logits; the last window has " + std::to_string(last_rows_)};
    if (top < 0 || top > kernels::kLogprobMaxTop) return {model::Status::Refused, "dory2: top_logprobs out of range"};
    if (!have_logits_) return {model::Status::Error, "dory2: no window has run, so there are no logits to read"};
    const int v = m_.geo().n_vocab;
    float* d_out = lp_ + kernels::row_logprobs_scratch_floats(kWindowRows, v);
    int32_t* d_picks = reinterpret_cast<int32_t*>(d_out + (size_t) kWindowRows * kernels::kLogprobStride);
    if (cudaMemcpyAsync(d_picks, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "dory2: the picks copy failed"};
    kernels::row_logprobs(logits_ + (size_t) row0 * v, n, v, d_picks, top, d_out, lp_, stream_);
    const size_t bytes = (size_t) n * kernels::kLogprobStride * sizeof(float);
    if (cudaGetLastError() != cudaSuccess || cudaMemcpyAsync(out, d_out, bytes, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "dory2: the logprobs read failed"};
    return {};
}

model::Result Dory2Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= last_rows_)
        return {model::Status::Refused,
                "dory2: row " + std::to_string(row) + " has no logits; the last window has " + std::to_string(last_rows_)};
    if (!have_logits_) return {model::Status::Error, "dory2: no window has run, so there are no logits to read"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "dory2: the window before the logits read failed"};
    const size_t vbytes = (size_t) m_.geo().n_vocab * sizeof(float);
    if (cudaMemcpy(out, logits_ + (size_t) row * m_.geo().n_vocab, vbytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "dory2: the logits copy failed"};
    return {};
}

size_t Dory2Session::running_bytes() const {
    return (size_t) state_size(m_.geo(), cache_.loops).running_bytes();
}

model::Result Dory2Session::chain_pass(int j) {
    Cache c = cache_;
    c.gdp = m_.chain_gdp();
    c.run_loops = 1;
    std::string err;
    if (!m_.forward().run(c, &draft_tok_, 1, draft_pos_ + j, draft_logits_, false, stream_, err))
        return fail(model::Status::Error, err);
    const int v = m_.geo().n_vocab;
    if (!kernels::sample_greedy_top_prob(draft_logits_, 1, v, nullptr, draft_pick_, draft_prob_, stream_))
        return {model::Status::Error, "dory2: the draft pick could not start"};
    return {};
}

model::Result Dory2Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    n_draft_ = 0;
    if (m_.loop_draft() < 1) return {model::Status::NotImplemented, "dory2: drafting is off"};
    if (model::Result s = settle(pos); !s.ok()) return s;
    n = (int) std::min<int64_t>(std::clamp(n, 1, m_.loop_draft()), m_.context() - pos - 1);
    if (pos < 1 || pos != state_pos_ || n < 1) return {};   // no drafts for this window
    cells_valid_ = std::min(cells_valid_, pos);             // the chain writes cells from pos on
    if (std::string e; !m_.forward().flush(cache_, stream_, e)) return fail(model::Status::Error, e);
    if (cudaMemcpyAsync(m_.chain_gdp(), cache_.gdp, running_bytes(), cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "dory2: copying the state for the drafts failed"};
    m_.chain_owner() = this;
    draft_tok_ = anchor;
    draft_pos_ = pos;
    if (model::Result r = chain_pass(0); !r.ok()) return r;
    n_draft_ = n;
    return {};
}

model::Result Dory2Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    int most = std::min(n_draft_, max_n);
    if (m_.chain_owner() != this) most = std::min(most, 1);   // another chat's drafts took the copy: the first is done, no more
    n_draft_ = 0;
    n = 0;
    // another pass costs as much as a 1-loop token: it pays while the drafts so far are likely enough to be kept together
    const int loops = cache_.loops;
    const float floor = loops <= 2 ? 0.85f : loops == 3 ? 0.78f : 0.73f;
    float all = 1.0f;
    for (int j = 0; j < most; ++j) {
        if (j > 0)
            if (model::Result r = chain_pass(j); !r.ok()) return r;
        int32_t pick = -1;
        float p = 0.0f;
        if (cudaMemcpyAsync(&pick, draft_pick_, sizeof pick, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaMemcpyAsync(&p, draft_prob_, sizeof p, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "dory2: the draft failed"};
        draft_tok_ = draft_skew_ ? (pick + draft_skew_) % m_.geo().n_vocab : pick;
        ids[j] = draft_tok_;
        conf[j] = p;
        if (need && !need(conf, j, most)) break;
        n = j + 1;
        all *= p;
        if (all < floor) break;
    }
    return {};
}

bool Dory2Session::disk_identity_extra(std::string& out) const {
    out = "dory2 loops " + std::to_string(cache_.loops) + (m_.geo().gdp_bf16 ? " gdp-state bf16" : "");
    return true;
}

model::Result Dory2Session::running_state(int64_t pos, bool save, core::RunningState& s) {
    if (pos < 0 || pos > m_.context()) return {model::Status::Error, "dory2: checkpoint position past the context"};
    if (save)
        if (model::Result d = settle(pos); !d.ok()) return d;
    if (save && pos != state_pos_)
        return {model::Status::Error, "dory2: a checkpoint at " + std::to_string(pos) + ", but the running state stands at " +
                                          std::to_string(state_pos_)};
    if (std::string e; save && !m_.forward().flush(cache_, stream_, e)) return fail(model::Status::Error, e);
    // Without `save` the call may only ask for the size, before restore_cells: running_restored checks the cells.
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "dory2: the window before a checkpoint failed"};
    s.head.clear();
    s.regions.clear();
    s.peer_regions.clear();
    s.further.clear();
    s.regions.push_back({(void*) cache_.gdp, (size_t) state_size(m_.geo(), cache_.loops).running_bytes()});
    s.stream = stream_;
    return {};
}

model::Result Dory2Session::running_restored(int64_t pos, const uint8_t* /*head*/) {
    if (pos < 0 || pos > cells_valid_) return {model::Status::Error, "dory2: checkpoint exceeds the valid cells"};
    win_rows_ = 0;
    cache_.pending = false;   // the restored state is current
    state_pos_ = pos;
    return {};
}

size_t Dory2Session::cells_bytes(int64_t positions) const {
    return (size_t) positions * (size_t) state_size(m_.geo(), cache_.loops).position_bytes();
}

model::Result Dory2Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > cells_valid_) return {model::Status::Error, "dory2: positions past the valid cells"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "dory2: the window before a save failed"};
    const Geometry& g = m_.geo();
    const Cache& c = cache_;
    const int attn = state_size(g, c.loops).attn;
    const size_t row = (size_t) g.n_kv_head * (size_t) g.head_dim * sizeof(uint16_t);
    const size_t bytes = (size_t) positions * row;
    kv.clear();
    const auto down = [&](const uint16_t* dev, size_t base, core::ConversationBuffer& to) {
        return to.visit(0, bytes, [&](uint8_t* p, size_t n, size_t at) {
            return basalt::core::device_copy(p, (const uint8_t*) dev + base + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        });
    };
    for (int s = 0; s < attn; ++s) {
        const size_t base = (size_t) s * (size_t) c.context * row;   // [instance][context][n_kv_head][head_dim]
        core::ConversationKv k;
        k.format = kCellFormat;
        k.page_size = 1;
        k.cells = positions;
        k.heads = g.n_kv_head;
        k.head_dim = g.head_dim;
        k.k.resize_for_overwrite(bytes);
        k.v.resize_for_overwrite(bytes);
        if (!down(c.k, base, k.k) || !down(c.v, base, k.v)) return {model::Status::Error, "dory2: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Dory2Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "dory2: positions past the context"};
    const Geometry& g = m_.geo();
    const Cache& c = cache_;
    const int attn = state_size(g, c.loops).attn;
    if (kv.size() != (size_t) attn) return {model::Status::Error, "dory2: a parked conversation has other caches"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "dory2: the window before a restore failed"};
    const size_t row = (size_t) g.n_kv_head * (size_t) g.head_dim * sizeof(uint16_t);
    const size_t bytes = (size_t) positions * row;
    const auto up = [&](uint16_t* dev, size_t base, const core::ConversationBuffer& from) {
        return from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
            return basalt::core::device_copy((uint8_t*) dev + base + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
        });
    };
    cells_valid_ = 0;
    state_pos_ = -1;
    win_rows_ = 0;
    for (int s = 0; s < attn; ++s) {
        const core::ConversationKv& k = kv[(size_t) s];
        if (k.format != kCellFormat || k.page_size != 1 || k.cells != positions || k.k.size() < bytes || k.v.size() < bytes)
            return {model::Status::Error, "dory2: a parked conversation has other caches"};
        const size_t base = (size_t) s * (size_t) c.context * row;
        if (!up(c.k, base, k.k) || !up(c.v, base, k.v)) return {model::Status::Error, "dory2: writing a cache back failed"};
    }
    cells_valid_ = positions;
    return {};
}

// ---- a batch pass's hooks (basalt/model/batch_driver.hpp)

bool Dory2Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    const auto no = [&](const std::string& e) {
        err = e.rfind("dory2: ", 0) == 0 ? e.substr(7) : e;
        return false;
    };
    if (r.n_tokens > kWindowRows) return no("a decode window is 1 to " + std::to_string(kWindowRows) + " rows");
    if (r.sampling && r.sampling->penalty_last_n > 0 && (!r.history || r.history_len <= 0))
        return no("repetition penalties need the window's token history");
    if (model::Result s = settle(r.pos); !s.ok()) return no(s.message);
    if (const std::string e = refuse(r.pos, r.n_tokens); !e.empty()) return no(e);
    if (r.pos == 0 && cudaMemsetAsync(cache_.gdp, 0, running_bytes(), stream_) != cudaSuccess)
        return no("zeroing the GDP state");
    if (r.pos == 0) state_pos_ = 0, cache_.pending = false;
    return true;
}

bool Dory2Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    std::vector<Lane>& lanes = m_.batch_lanes();
    lanes.clear();
    for (int i = 0; i < v.n; ++i) {
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        lanes.push_back({&static_cast<Dory2Session*>(v.ss[i])->cache_, sg.row0, sg.rows, sg.pos0});
    }
    if (!m_.forward().batch_stage(lanes.data(), v.n, v.w.tokens.data(), v.stream, err)) return false;
    for (int i = 0; i < v.n; ++i) {   // the pass goes out: each state is unknown until batch_take (a refused call leaves them)
        Dory2Session& s = *static_cast<Dory2Session*>(v.ss[i]);
        s.state_pos_ = -1;
        s.cells_valid_ = std::min(s.cells_valid_, v.w.segs[(size_t) i].pos0);
        s.have_logits_ = false;
        s.win_rows_ = 0;
    }
    key.push_back((uint64_t) std::min(m_.forward().batch_chunks(), 64));   // 64 splits at most: above it every launch is the same
    return true;
}

bool Dory2Session::batch_forward(const model::BatchView& v, std::string& err) {
    return m_.forward().batch(m_.batch_lanes().data(), v.n, m_.batch_logits(), v.stream, err);
}

void Dory2Session::batch_take(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const size_t V = (size_t) m_.geo().n_vocab, bytes = V * sizeof(float);
    take_err_.clear();
    if (cudaMemcpyAsync(logits_, m_.batch_logits() + (size_t) sg.row0 * V, (size_t) sg.rows * bytes, cudaMemcpyDeviceToDevice,
                        v.stream) != cudaSuccess ||
        (r.logits && cudaMemcpyAsync(r.logits, logits_ + (size_t) (sg.rows - 1) * V, bytes, cudaMemcpyDeviceToHost, v.stream) !=
                         cudaSuccess))
        take_err_ = "the logits copy failed";
    if (model::Result t = take_sampling(r); !t.ok()) take_err_ = t.message;
    last_rows_ = sg.rows;
    have_logits_ = true;
    if (sg.rows == 1) {
        state_pos_ = cells_valid_ = r.pos + 1;
    } else {   // as decode_window: the state stands at the window's start until decode_kept
        state_pos_ = win_pos_ = r.pos;
        win_rows_ = sg.rows;
        win_first_ = sg.row0;
    }
}

const int32_t* Dory2Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int row = sg.rows - v.head[i];
    int32_t* out = m_.batch_picks_host() + sg.row0;
    err = take_err_;
    if (!err.empty()) return nullptr;
    kernels::SamplerParams sp = sampling_;
    sp.logit_bias = bias_on_ ? bias_ : nullptr;
    sp.counter += (uint64_t) row;   // the draw index of the first head row
    if (model::Result d = start_draw(sp, row, v.head[i], out); !d.ok()) {
        err = d.message;
        return nullptr;
    }
    return out;
}

// One draw call when every chat has one row and no history, bias or mask: all greedy, or all sampled with lists the row
// sampler takes. Each pick is the one the chat's own call makes.
bool Dory2Session::batch_draw_together(const model::BatchView& v) {
    int greedy = 0;
    kernels::SamplerParams own[kBatchRows];
    for (int i = 0; i < v.n; ++i) {
        const model::DecodeRequest& r = v.reqs[i];
        if (v.head[i] != 1 || v.w.segs[(size_t) i].rows != 1 || static_cast<Dory2Session*>(v.ss[i])->bias_on_) return false;
        if (r.sampling) own[i] = *r.sampling;
        else own[i].greedy = true;
        if (own[i].penalty_last_n > 0) return false;
        greedy += own[i].greedy || own[i].temperature <= 0.0f;
    }
    if (greedy == v.n) return true;
    return greedy == 0 && kernels::sample_rows_supported(own, v.n, m_.geo().n_vocab, v.stream);
}

bool Dory2Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    kernels::SamplerParams own[kBatchRows];
    for (int i = 0; i < v.n; ++i) {
        const Dory2Session& s = *static_cast<Dory2Session*>(v.ss[i]);
        own[i] = s.sampling_;
        err = s.take_err_;
        if (!err.empty()) return false;
    }
    const int V = m_.geo().n_vocab;
    int32_t *dev = m_.batch_picks(), *host = m_.batch_picks_host();
    if (own[0].greedy || own[0].temperature <= 0.0f) kernels::sample_tokens(m_.batch_logits(), v.n, V, nullptr, 0, own[0], dev, v.stream);
    else kernels::sample_rows_sorted(m_.batch_logits(), v.n, V, nullptr, 0, own, dev, v.stream);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(host, dev, (size_t) v.n * sizeof(int32_t), cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
        err = "the pick failed";
        return false;
    }
    for (int i = 0; i < v.n; ++i) picks[i] = host + i;
    return true;
}

bool Dory2Session::batch_end(std::optional<cudaError_t> synced) {
    const bool ok = synced.has_value() && *synced == cudaSuccess;
    if (!ok) m_.batch_failed();
    return ok;
}

}  // namespace basalt::models::dory2
