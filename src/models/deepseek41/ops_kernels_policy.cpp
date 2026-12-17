#include "models/deepseek41/ops_kernels_internal.hpp"

namespace basalt::models::deepseek41 {

bool KernelOps::policy_inputs(std::string& err) {
    if (m_.tiers().diag_tier_package.empty()) return true;
    core::ExpertPolicyRequirements requirements;
    if (!core::expert_policy_requirements(m_.tiers().diag_tier_package, g_.n_layers, g_.n_expert, requirements, err)) return false;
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
    policy_router_dimensions_ = requirements.router_context;
    return true;
}

void KernelOps::set_policy_features(const float* features, bool active) {
    policy_active_ = active;
    if (features) std::copy(features, features + 56, policy_prompt_.data());
    else policy_prompt_.fill(0.0f);
}

}  // namespace basalt::models::deepseek41
