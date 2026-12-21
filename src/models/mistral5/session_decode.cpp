// src/models/mistral5/session_decode.cpp - a Mistral 5 session's decode windows, the sampling calls on a window's rows, the
// experts' reports and SLEEP.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// The serving loop calls end_prompt even when a cached prefix leaves only the anchor.
void Session::end_prompt() {
    ds_.cached_anchor.clear();
    if (m_.slots() == 1) m_.experts()->new_request();
}

model::Result Session::decode_window(const model::DecodeRequest& original) {
    auto r = original;
    // A single attempt may use the previous chain, and only at the same
    // settled state. An intervening settle, trim or restore invalidates it.
    const bool cached = ds_.cached_anchor.matches(r.pos, r.tokens, r.n_tokens) &&
                        win_rows_ == 0 && win_pos_ == r.pos && mtp_next_ == r.pos - 1;
    ds_.cached_anchor.clear();
    ds_.probe = r.probe_first_draft;   // every window, including reads, replaces a skipped launch's permission
    const int offered = std::exchange(ds_.offered, 0);
    ds_.collect = ds_.probe && r.sampling && proposal::eligible(*r.sampling) && !r.history && !r.history_len &&
                  !draws_.bias_on() && m_.slots() == 1 && !m_.batch_rows() && m_.mtp() && m_.draft_map() &&
                  !m_.experts()->peer() && g_.n_embd == 3072 && g_.n_vocab == 262144 && g_.n_latent == 768 &&
                  g_.n_used == 10 && g_.n_expert == 512 && g_.n_moe == 28;
    if (r.n_tokens < 1) return {model::Status::Error, "mistral5: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;   // a refusal leaves the state as it was
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    stale_ = true;   // until the window is in
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    // Only the just-completed solo draft may supply scores. Validate its entire requested prefix first.
    // All lists are consumed on the host before reusing that pinned tail for the tiny proposal upload.
    int32_t tokens[1 + proposal::kDepth];
    bk::SamplerParams corrected;
    if (cached && ds_.collect && r.proposal_rows && r.tree_accepted && r.drawn_drafts && r.row_tokens &&
        !r.next_token && !r.logits && r.n_tokens > 1 && r.n_tokens <= w_.R && r.n_tokens - 1 <= offered &&
        std::equal(r.tokens + 1, r.tokens + r.n_tokens, ds_.io_h + Drafts::kPicks)) {
        const auto* lists = reinterpret_cast<const bk::MxScreenRows*>(ds_.io_h + Drafts::kLists);
        proposal::Table q{};
        const int depth = proposal::plan(lists, r.tokens + 1, r.n_tokens - 1, *r.sampling, q);
        if (depth) {
            auto* host = ds_.io_h + Drafts::kLists;
            auto* device = reinterpret_cast<proposal::Table*>(ds_.io + Drafts::kLists);
            std::memcpy(host, &q, sizeof(q));
            if (cudaMemcpyAsync(device, host, sizeof(q), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return {model::Status::Error, "mistral5: staging the proposal failed"};
            corrected = *r.sampling;
            corrected.drafts = device->draft;
            corrected.q_ids = device->ids[0];
            corrected.q_p = device->prob[0];
            corrected.q_n = proposal::kChoices;
            corrected.n_drawn = depth;
            tokens[0] = r.tokens[0];
            std::copy_n(q.draft, depth, tokens + 1);
            r.sampling = &corrected;
            r.tokens = tokens;
            r.n_tokens = depth + 1;
        }
    }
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
        bool compact = false;
        const int32_t* p = draw(r, t0, head, stream_, err, &compact);
        if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the pick failed"};
        // Invalid or overfull rows request a complete resample before any
        // token reaches the caller. The original parameters include the counter.
        if (compact && std::any_of(p, p + head, [](int32_t id) { return id < 0; })) {
            p = draw(r, t0, head, stream_, err);
            if (!p || core::window_sync::host_sync(stream_) != cudaSuccess)
                return {model::Status::Error, "mistral5: full sampler retry failed"};
        }
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                              cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the window failed"};
    if (r.sampling == &corrected) {
        int accepted = 0;
        while (accepted + 1 < r.n_tokens && r.row_tokens[accepted] == tokens[accepted + 1]) ++accepted;
        *r.tree_accepted = accepted;
        *r.proposal_rows = r.n_tokens;
        sampling_ = *original.sampling;
    }
    // Settle will still commit the target state and write every other row.
    if (cached) mtp_next_ = r.pos;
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
    if (!draws_.redraw(h, row, sampling_, allow_mask, bias, false, pick_, &t, e)) return {model::Status::Error, "mistral5: " + e};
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
    core::ExpertTier* t = m_.tier();
    return core::tier_info_words({&t, 1}, m_.kv_fmt() == KvFmt::Fp8 ? "kv=fp8" : "kv=int8");
}

Session::ExpertCounts Session::expert_counts() const {
    const core::ExpertTier* t = m_.tier();
    if (t && m_.experts()->off_card()) return {t->hits() + m_.experts()->routed_hits(), t->lookups(), t->offloaded(), t->file_lookups()};
    return {lookups_, lookups_, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    core::ExpertTier* const t = m_.tier();
    return core::tier_cards({&t, 1});
}

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    core::ExpertTier* const t = m_.tier();
    return core::tier_map({&t, 1}, total, homes, routed);
}

// SLEEP: the card's expert copies go back to the driver (every expert is in RAM); WAKE takes them again, refilled with the
// ones it held.
model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string e;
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

}  // namespace basalt::models::mistral5
