// src/program/serve/wide_verify.hpp - per-request limits on long history proposals.
#pragma once

#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::program::serve {

class WideVerify {
public:
    static constexpr int kRows = 32;

    int rows(int64_t completed, bool low_ram) const {
        return low_ram || completed < retry_at_ ? kRows / 2 : kRows;
    }

    // propose_after counts the speculative prefix too. For sampled text
    // require six committed tokens before paying for a wide copy.
    static bool rejoin(int matched, int neural, bool sampled) {
        return matched >= 6 + (sampled ? neural : 0);
    }

    // A record prediction needs at least seven drafts. After an early
    // mismatch, verify just that prefix until it succeeds. Only sampled
    // record predictions teach this limit, independently of suffix copies.
    int forecast_drafts(int proposed) const {
        return probe_forecast_ ? std::min(proposed, kProbeDrafts) : proposed;
    }

    void observe_forecast(int accepted) { probe_forecast_ = accepted < kProbeDrafts; }

    // Price only full windows. A slow one with experts in host memory gives
    // the next few windows a smaller working set before trying full width
    // again. Bound the influence of a single stall on the moving average.
    void observe(int64_t completed, double ms, bool host_experts) {
        if (!(ms > 0)) return;
        if (usual_ms_ == 0) usual_ms_ = ms;
        const double slow = 1.5 * usual_ms_;
        if (host_experts && ms > slow) retry_at_ = completed + 4;
        usual_ms_ += (std::min(ms, slow) - usual_ms_) / 8;
    }

private:
    static constexpr int kProbeDrafts = 7;
    bool probe_forecast_ = false;
    double usual_ms_ = 0;
    int64_t retry_at_ = 0;
};

// A matching suffix or repeated record proposes plain ids, never draws from
// the draft distribution. The target still samples each row at its absolute
// counter and discards the suffix starting at the first disagreement.
template <class Slot> inline bool verify_plain_ids(const Slot& sl, const basalt::kernels::SamplerParams& sp) {
    if (sp.greedy) return true;
    return sp.temperature > 0.f && sp.temperature <= 1.f && sp.think_temperature < 0.f &&
           ((sp.top_k > 0 && sp.top_k <= basalt::kernels::kSamplerNarrowMax) ||
            (sp.top_k <= 0 && sp.top_p == 1.f && sp.min_p > 0.f && sp.min_p <= 1.f && sp.penalty_last_n == 0 && sp.smooth_factor == 0.f)) &&
           sp.xtc_prob <= 0.f && sp.dyna_low == sp.dyna_high && (!sl.guard || !sl.guard->on());
}

template <class Slot, class Session> inline bool plain_copy(const Slot& sl, Session& s) {
    return sl.sfx && sl.imgs.empty() && sl.lp_top < 0 && !sl.script_guard.on && sl.bias.empty() &&
           s.max_window() == 4 && s.max_lookup_window() >= WideVerify::kRows && s.copy_drafts() && s.measured_rounds() &&
           s.batch_rows() == 0;
}

// The slot has backing for the normal neural window. A history extension
// may cross the next page. If only that page is refused, rebuild the entire
// request at the original width, including sampler history and row pointers.
template<class Session, class Window, class Begin>
model::Result back_window(Session& session, Window& w, Begin begin) {
    if (w.reading || w.T <= session.max_window()) return {};
    const auto r = session.kv_back(w.d.pos + w.T);
    if (r.status != model::Status::Refused) return r;
    const auto start = w.round0;
    w = Window{};
    w.round0 = start;
    begin(session.max_window());
    return {};
}

// Only an unseeded, all-neural chain can be shortened by the sampler.
inline bool sample_proposals(const model::DecodeRequest& d, int neural) {
    return d.probe_first_draft && d.sampling && d.sampling->draw_drafts && d.tree_accepted && d.drawn_drafts &&
           d.n_tokens > 1 && d.n_tokens <= 4 && neural == d.n_tokens - 1 && !d.history && !d.history_len;
}

}  // namespace basalt::program::serve
