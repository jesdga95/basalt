#include "basalt/core/expert_tier.hpp"

#include "basalt/log.hpp"

namespace basalt::core {

void ExpertTier::set_policy_context(bool active, const float* prompt_features) {
    if (!learned_.enabled()) return;
    if (active && !guard_.active()) active = false;
    if (active && !policy_active_) {
        learned_.reset();
        context_token_ = 0;
        guard_started_ = std::chrono::steady_clock::now();
        guard_policy_ns_ = policy_layer_ns_ + policy_victim_ns_ + policy_projection_ns_;
        guard_read_ = (uint64_t) read_;
    }
    policy_active_ = active;
    if (policy_prompt_.size() != learned_.prompt_feature_count()) policy_prompt_.assign(learned_.prompt_feature_count(), 0.0f);
    else std::fill(policy_prompt_.begin(), policy_prompt_.end(), 0.0f);
    if (prompt_features) std::copy(prompt_features, prompt_features + policy_prompt_.size(), policy_prompt_.begin());
}

int ExpertTier::policy_victim(int layer, const int32_t* ids, int k, std::vector<double>& scores) {
    const auto started = std::chrono::steady_clock::now();
    if (scores.empty()) scores.assign((size_t) n_expert_, -1.0);
    int best = -1;
    double best_score = 0;
    const size_t base = (size_t) layer * n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        if (ram_idx_[base + e] < 0) continue;
        bool busy = false;
        for (int i = 0; i < k; ++i) busy = busy || ids[i] == e;
        if (busy) continue;
        double score = scores[(size_t) e];
        if (score < 0) {
            score = learned_.score(layer, e, (int) ExpertHome::Ram);
            scores[(size_t) e] = score;
            ++policy_scores_;
        }
        if (best < 0 || score < best_score || (score == best_score && stamp_[base + e] < stamp_[base + best])) {
            best = e;
            best_score = score;
        }
    }
    policy_victim_ns_ += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - started).count();
    ++policy_victims_;
    if (!learned_.valid()) {
        policy_active_ = false;
        basalt::log::warn(s_.area.c_str(), "expert policy fallback to LRU: %s", learned_.error().c_str());
        return core::policy::pick_victim(&ram_idx_[base], &stamp_[base], n_expert_, ids, k);
    }
    return best;
}

}  // namespace basalt::core
