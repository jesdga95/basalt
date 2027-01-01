// src/models/deepseek41/session_pair.cpp - lab: LAB_PAIR, two chats at once on the two cards of a split: while the second card runs its layers for one chat's window, the first runs its own for the other's.
#include "basalt/core/lab_clock.hpp"
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

bool Session::halves_apart() const { return split_ && m_.adapters() == nullptr && drafter_ && drafter_card_ == head_ && feat_first_on_[0] < 0 && dump_dir_.empty() && m_.mirrored() < 0 && look_limit() <= 0.0f; }

bool Session::pairs() const {
    static const bool on = [] { const char* v = std::getenv("LAB_PAIR"); return v != nullptr && std::atoi(v) > 1; }();
    return on && halves_apart();
}

void Session::half_graphs() {
    if (!half_head_g_.empty()) return;
    half_head_g_.assign((size_t) g_.n_layers * 4, nullptr);
    half_tail_g_.assign((size_t) g_.n_layers, nullptr);
}

// lab: LAB_PAIR: a chat's window in two halves, beside another chat's. The first card's layers, on the serving thread: its rows then wait in a hand-off slot.
model::Result Session::lone_stage0(const model::DecodeRequest& r) {
    const int T = r.n_tokens;
    if (T < 1 || T > kMaxWindow || (!r.row_tokens && T > 1)) return {model::Status::Error, "deepseek41: half a window of " + std::to_string(T) + " rows"};
    half_graphs();
    if (reply_from_ < 0 || r.pos < reply_from_) reply_from_ = r.pos;
    in_prompt_ = false;
    careful_pos_ = -1;
    ToCard here(*this, 0);
    if (void* const last = m_.half_stream(); last != nullptr && last != stream_) (void) cudaStreamSynchronize((cudaStream_t) last);   // the other chat's half: its rows have crossed, this costs nothing
    m_.half_stream() = stream_;
    err_.clear();
    LossyWindow lossy(*this, 0, 1);
    if (lossy_ && (!wait_start().empty() || !care_ids().empty())) set_care(care_ids().empty() ? 0u : careful_tokens(r.tokens, T, r.pos), r.pos, 0, 1);
    kv_valid_ = std::min(kv_valid_, r.pos);
    if (flush_features(r.pos, err_) && step_impl(r.tokens, T, r.pos, false, nullptr, nullptr, Half::First)) return {};
    for (cudaStream_t s : {stream_, mix_st_, eng_st_, row_st_}) (void) cudaStreamSynchronize(s);
    op_[0]->end_window();
    return {model::Status::Error, err_.empty() ? "deepseek41: the first card's half of a chat's window failed" : err_};
}

// ... and the second card's, on a thread of its own: from the hand-off slot to the picks.
model::Result Session::lone_stage1(const model::DecodeRequest& r) {
    const int T = r.n_tokens;
    if (cudaSetDevice(cs_[(size_t) card_].dev) != cudaSuccess) return {model::Status::Error, "deepseek41: the second card's half of a chat's window has no card"};
    std::string err;
    if (!prepare_draw(r, err)) return {model::Status::Error, err};
    bool ok = false;
    {
        LossyWindow lossy(*this, head_, head_ + 1);
        ToCard there(*this, head_);
        if (lossy_ && (!wait_start().empty() || !care_ids().empty())) set_care(care_ids().empty() ? 0u : careful_tokens(r.tokens, T, r.pos), r.pos, head_, head_ + 1);
        err_.clear();
        ok = step_impl(r.tokens, T, r.pos, true, T == 1 && r.next_token != nullptr ? r.next_token : r.row_tokens, r.logits, Half::Second);
    }
    if (!ok) {
        ToCard there(*this, head_);
        for (cudaStream_t s : {stream_, mix_st_, eng_st_, row_st_}) (void) cudaStreamSynchronize(s);
        return {model::Status::Error, err_.empty() ? "deepseek41: the second card's half of a chat's window failed" : err_};
    }
    feat_pos0_ = r.pos, feat_n_ = T;
    kv_valid_ = (int64_t) hist_.size();
    return {};
}

// The names of the first card's map for layers of this card, left by the other thread: the window they are for comes after the one at work.
void Session::take_sent(int il) {
    std::vector<Foresee::Name> got;
    {
        const std::lock_guard<std::mutex> g(m_.see()->sent_mu);
        got.swap(m_.see()->sent);
    }
    if (got.empty()) return;
    (void) il;
    std::string err;
    core::ExpertTier* const tier = op_[(size_t) card_]->expert_tier(err);
    if (tier == nullptr) return;
    static const int most = [] { const char* v = std::getenv("LAB_FORESEE_MOST"); return v != nullptr ? std::clamp(std::atoi(v), 1, 32) : 8; }();
    int32_t pick[32];
    int k = 0;
    const int lo = m_.tier_lo(card_);
    for (const Foresee::Name& n : got) {
        const int l = n.id / g_.n_expert - lo, e = n.id % g_.n_expert;
        if (tier->at_hand_or_coming(l, e)) tier->keep_for_now(l, e, true, 2);
        else if (k < most) pick[k++] = n.id;
    }
    std::sort(pick, pick + k);
    for (int i = 0; i < k; ++i) {
        const int l = pick[i] / g_.n_expert - lo, e = pick[i] % g_.n_expert;
        seen_[2] += 1, seen_[3] += tier->early(l, e, nullptr, 0, 1);
        tier->keep_for_now(l, e, true, 2);
    }
}

}  // namespace basalt::models::deepseek41
