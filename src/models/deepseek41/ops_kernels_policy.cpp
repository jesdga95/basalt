#include "models/deepseek41/ops_kernels_internal.hpp"

namespace basalt::models::deepseek41 {

bool KernelOps::policy_inputs(std::string& err) {
    const int nl = g_.n_layers;
    core::ExpertPolicyRequirements requirements;
    if (!m_.tiers().diag_tier_package.empty()) {
        if (!core::expert_policy_requirements(m_.tiers().diag_tier_package, nl, g_.n_expert, requirements, err)) return false;
        if (requirements.prompt_features != 0 && requirements.prompt_features != 56) {
            err = "deepseek41: cache policy needs an unsupported prompt-feature width";
            return false;
        }
        if ((requirements.inputs & BASALT_EXPERT_POLICY_SINGLE_SESSION) && m_.sessions() > 1) {
            err = "context expert policy: concurrent sessions are not supported";
            return false;
        }
        router_runtime_ = (requirements.inputs & BASALT_EXPERT_POLICY_ROUTER_SCORES) != 0;
        context_runtime_ = requirements.router_context != 0;
    }
    if (!m_.router_trace_path().empty() || router_runtime_) {
        std::string path = m_.router_trace_path();
        if (m_.cards() > 1) path += ".card" + std::to_string(card_);
        if (!path.empty() && !trace_.open(path, nl, g_.n_expert, m_.tier_lo(card_), (uint64_t) m_.router_trace_limit(), err,
                                          m_.router_context_dimensions())) return false;
        router_logits_host_.assign(nl, nullptr);
        router_bias_host_.assign(nl, nullptr);
        router_logits_dev_.assign(nl, nullptr);
        router_bias_dev_.assign(nl, nullptr);
        constexpr unsigned flags = cudaHostAllocPortable | cudaHostAllocMapped;
        for (int il = 0; il < nl; ++il) {
            if (m_.card_of(il) != card_) continue;
            if (!sc_->host((void**) &router_logits_host_[il], (size_t) g_.n_expert * sizeof(float), flags) ||
                !sc_->host((void**) &router_bias_host_[il], (size_t) g_.n_expert * sizeof(float), flags) ||
                cudaHostGetDevicePointer((void**) &router_logits_dev_[il], router_logits_host_[il], 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &router_bias_dev_[il], router_bias_host_[il], 0) != cudaSuccess) {
                err = "deepseek41: cannot allocate router-score trace slots";
                return false;
            }
        }
    }
    const int dimensions = std::max(m_.router_context_dimensions(), (int) requirements.router_context);
    if (!context_projection_.open(g_.n_embd, dimensions, err)) return false;
    context_values_.resize((size_t) dimensions);
    return true;
}

void KernelOps::set_policy_features(const float* features, bool active) {
    policy_active_ = active;
    if (features) std::copy(features, features + 56, policy_prompt_.data());
    else policy_prompt_.fill(0.0f);
}

void KernelOps::stage_router_scores(int layer, int n_tokens, const float* logits, const float* bias, void* stream) {
    if ((!trace_.enabled() && !router_runtime_) || n_tokens != 1) return;
    copy_words(logits, router_logits_dev_[layer], g_.n_expert, stream);
    copy_words(bias, router_bias_dev_[layer], g_.n_expert, stream);
}

bool KernelOps::write_router_trace(int layer, std::string& err) {
    if (router_rows_ != 1) return true;
    const float* context = nullptr;
    const bool active = context_runtime_ && tier_ && tier_->policy_active();
    if (context_projection_.dimensions() && (trace_.enabled() || active)) {
        const auto started = std::chrono::steady_clock::now();
        context_projection_.project(h_x_, context_values_.data());
        if (active) tier_->note_policy_overhead((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count());
        context = context_values_.data();
    }
    if (!trace_.enabled()) return true;
    return trace_.write(layer, router_position_, router_rows_, router_logits_host_[layer], router_bias_host_[layer], err, context);
}

}  // namespace basalt::models::deepseek41
