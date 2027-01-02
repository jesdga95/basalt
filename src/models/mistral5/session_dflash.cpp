// src/models/mistral5/session_dflash.cpp - a Mistral 5 session's block drafter (dflash.hpp), in the MTP block's place: the
// taps of the rows its forward runs, the kept rows of the slots' windows, and their blocks of drafts in one pass.
#include "models/mistral5/session_internal.hpp"

#include "basalt/kernels/elementwise.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

void Session::tap(const Taps& t, int layer, const void* x, bool bf16) {
    const int slot = t.to ? m_.dflash()->geo().tap_slot(layer) : -1;
    if (slot < 0) return;
    const int64_t E = g_.n_embd, ld = m_.dflash()->tap_ld();
    uint16_t* to = t.to + slot * E;
    if (bf16) bk::copy_2d_bf16(to, ld, static_cast<const uint16_t*>(x) + t.row0 * E, E, t.rows, stream_);
    else bk::copy_2d_f32_to_bf16(to, ld, static_cast<const float*>(x) + t.row0 * E, E, t.rows, stream_);
}

bool Session::dflash_keep(Session* const* ss, const int* kept, int count, std::string& err) {
    Dflash* const df = m_.dflash();
    if (!df) return true;
    std::vector<DflashCommit> on;
    for (int i = 0; i < count; ++i) {
        Session& s = *ss[i];
        const int n = std::min(kept[i], s.win_rows_);
        const bool done = s.dflash_state_.end >= s.win_pos_ + n && s.dflash_state_.from <= s.win_pos_ &&
                          s.kept_taps_ == s.win_taps_;
        if (n < 1 || done || s.win_taps_ != m_.taps_window()) continue;
        s.kept_taps_ = s.win_taps_;
        on.push_back({&s.dflash_state_, s.win_row0_, n, s.win_pos_});
    }
    return on.empty() || df->commit_batch(on.data(), (int) on.size(), df->window_taps(), stream_, err);
}

model::Result Session::decode_kept(model::ModelSession* const* sessions, const int* kept, int n) {
    if (!m_.dflash() || n < 1) return {};
    std::vector<Session*> ss((size_t) n);
    for (int i = 0; i < n; ++i) ss[(size_t) i] = static_cast<Session*>(sessions[i]);
    std::string err;
    if (!dflash_keep(ss.data(), kept, n, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    return {};
}

model::Result Session::dflash_ready(int64_t pos, int& n) {
    dflash_state_.pending = 0;
    n = std::min(n, m_.drafts());
    if (n < 1 || pos < 1 || pos + n > m_.context() || !ensured(pos + n).ok()) {   // unbacked: no drafts
        n = 0;
        return {};
    }
    std::string err;
    if (!prompt_end(err, /*defer_peer=*/true)) return {model::Status::Error, "mistral5: " + err};
    if (stale_ || !settle(pos, err)) {   // the next window reports what is wrong
        n = 0;
        return {};
    }
    dflash_state_.resume_at(pos);
    return {};
}

model::Result Session::dflash_begin(int32_t anchor, int64_t pos, int n) {
    model::ModelSession* self = this;
    return dflash_batch(&self, &anchor, &pos, &n, 1);
}

model::Result Session::dflash_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                                    int count) {
    std::vector<DflashDraft> on;
    for (int i = 0; i < count; ++i) {
        Session& s = *static_cast<Session*>(peers[i]);
        int k = n[i];
        if (model::Result r = s.dflash_ready(pos[i], k); !r.ok()) return r;
        if (k == 0) continue;
        m_.draft_ctx(nullptr, 0, anchors[i], stream_);
        on.push_back({&s.dflash_state_, anchors[i], pos[i], k});
    }
    std::string err;
    if (!on.empty() && !m_.dflash()->draft_batch(on.data(), (int) on.size(), stream_, err))
        return {model::Status::Error, "mistral5: the drafter: " + err};
    return {};
}

model::Result Session::dflash_end(int32_t* ids, float* conf, int max_n, int& n) {
    if (dflash_state_.pending == 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
    m_.dflash()->take(dflash_state_, ids, conf, max_n, n);
    return {};
}

}  // namespace basalt::models::mistral5
