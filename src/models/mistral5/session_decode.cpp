// src/models/mistral5/session_decode.cpp - a Mistral 5 session's decode windows, the sampling calls on a window's rows, the
// experts' reports and SLEEP.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {
std::vector<core::ExpertTier*> tiers_of(const Mistral5Model& m) {
    std::vector<core::ExpertTier*> out;
    out.reserve((size_t) m.cards());
    for (int c = 0; c < m.cards(); ++c) out.push_back(m.tier(c));
    return out;
}
}  // namespace

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "mistral5: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;   // a refusal leaves the state as it was
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    stale_ = true;   // until the window is in
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += w_.R) {
        const int n = std::min(w_.R, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        if (t0 > 0 && !settle(r.pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, nullptr, err)) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        head_rows_ = head;
        if (!want) continue;
        const int32_t* p = draw(r, t0, head, stream_, err);
        if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the pick failed"};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                              cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the window failed"};
    stale_ = false;
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "mistral5: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: the row is not in the last window"};
    int32_t t = 0;
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_};
    if (!draws_.redraw(h, row, sampling_, allow_mask, bias, false, pick_ + 24, &t, e)) return {model::Status::Error, "mistral5: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_)
        return {model::Status::Error, "mistral5: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_};
    if (draws_.logprobs(h, row0, n, picks, top, lp_, d_out, pick_ + w_.R, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "mistral5: the log probabilities failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: no logits for that row"};
    if (core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "mistral5: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

std::string Session::info_words() const {
    const std::vector<core::ExpertTier*> ts = tiers_of(m_);
    return core::tier_info_words(ts, m_.kv_fmt() == KvFmt::Fp8 ? "kv=fp8" : "kv=int8");
}

Session::ExpertCounts Session::expert_counts() const {
    const std::vector<core::ExpertTier*> ts = tiers_of(m_);
    bool off = false;
    for (int c = 0; c < m_.cards(); ++c)
        if (m_.experts(c) && m_.experts(c)->off_card()) off = true;
    if (off) return core::tier_counts(ts);
    return {lookups_, lookups_, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    const std::vector<core::ExpertTier*> ts = tiers_of(m_);
    return core::tier_cards(ts);
}

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const std::vector<core::ExpertTier*> ts = tiers_of(m_);
    if (!m_.split() || !m_.mtp()) return core::tier_map(ts, total, homes, routed);
    // Card 0's tier holds its block MoE layers and then the MTP layer, but the map lists every block layer of
    // every card first and the MTP layer last (core/expert_map.hpp). Move card 0's MTP pairs to the end.
    std::vector<uint8_t> pair_home, mtp_home;
    std::vector<uint32_t> lookups, mtp_look;
    bool any = false;
    const size_t per = (size_t) std::max(g_.n_expert, 0);
    for (size_t ci = 0; ci < ts.size(); ++ci) {
        core::ExpertTier* t = ts[ci];
        if (!t) continue;
        std::vector<uint8_t> ch;
        std::vector<uint32_t> cl;
        t->expert_pairs(ch, cl);
        if (ci == 0 && per > 0) {
            const size_t at = (size_t) std::max(m_.tier_block_layers(0), 0) * per;
            if (at + per <= ch.size()) {
                mtp_home.assign(ch.begin() + (ptrdiff_t) at, ch.begin() + (ptrdiff_t) (at + per));
                if (cl.size() == ch.size()) mtp_look.assign(cl.begin() + (ptrdiff_t) at, cl.begin() + (ptrdiff_t) (at + per));
                ch.erase(ch.begin() + (ptrdiff_t) at, ch.begin() + (ptrdiff_t) (at + per));
                if (cl.size() == ch.size() + per) cl.erase(cl.begin() + (ptrdiff_t) at, cl.begin() + (ptrdiff_t) (at + per));
            }
        }
        pair_home.insert(pair_home.end(), ch.begin(), ch.end());
        lookups.insert(lookups.end(), cl.begin(), cl.end());
        any = true;
    }
    pair_home.insert(pair_home.end(), mtp_home.begin(), mtp_home.end());
    lookups.insert(lookups.end(), mtp_look.begin(), mtp_look.end());
    total = (int64_t) pair_home.size();
    core::expert_map_build(pair_home, lookups, homes, routed);
    return any;
}

// SLEEP: the card's expert copies go back to the driver (every expert is in RAM); WAKE takes them again, refilled with the
// ones it held.
model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string e;
    if (!m_.split()) {
        core::ExpertTier* t = m_.tier();
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
        if (!prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
        if (!m_.experts()->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + e};
        if (low) {
            t->lend_all();
        } else {
            if (!t->reclaim(e, true)) return {model::Status::Error, "mistral5: " + e};
            t->grow();
        }
        if (!m_.experts()->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + e};
        expert_slots = t->gpu_slots();
        return {};
    }
    if (!prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    expert_slots = 0;
    for (int c = 0; c < m_.cards(); ++c) {
        const core::OnDevice on(m_.card_device(c));
        const cudaStream_t st = stream_of(c);
        core::ExpertTier* t = m_.tier(c);
        TierExperts* ex = m_.experts(c);
        if (!t || !ex) continue;
        if (cudaStreamSynchronize(st) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
        if (!ex->prompt_begin(st, e) || cudaStreamSynchronize(st) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + e};
        if (low) {
            t->lend_all();
        } else {
            if (!t->reclaim(e, true)) return {model::Status::Error, "mistral5: " + e};
            t->grow();
        }
        if (!ex->prompt_begin(st, e) || cudaStreamSynchronize(st) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + e};
        expert_slots += t->gpu_slots();
    }
    return {};
}

}  // namespace basalt::models::mistral5
