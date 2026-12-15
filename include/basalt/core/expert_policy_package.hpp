#pragma once

#include "basalt/expert_policy/abi.h"
#include "basalt/platform/dynlib.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

struct ExpertPolicyRequirements {
    uint32_t inputs = 0;
    uint32_t router_context = 0;
    uint32_t prompt_features = 0;
};

bool expert_policy_requirements(const std::string& package, int layers, int experts, ExpertPolicyRequirements& out,
                                std::string& err);

class ExpertPolicyPackage {
public:
    ExpertPolicyPackage();
    ~ExpertPolicyPackage();
    ExpertPolicyPackage(const ExpertPolicyPackage&) = delete;
    ExpertPolicyPackage& operator=(const ExpertPolicyPackage&) = delete;

    bool open(const std::string& package, int layers, int experts, const std::vector<int32_t>& rank, int main_homes,
              int gpu_per_layer, std::string& err);
    bool enabled() const { return model_ != nullptr; }
    bool needs_router_scores() const { return (requirements_.inputs & BASALT_EXPERT_POLICY_ROUTER_SCORES) != 0; }
    bool needs_context() const { return (requirements_.inputs & BASALT_EXPERT_POLICY_PROMPT_FEATURES) != 0; }
    bool scalar_only() const { return (requirements_.inputs & BASALT_EXPERT_POLICY_SCALAR_ONLY) != 0; }
    bool single_session() const { return (requirements_.inputs & BASALT_EXPERT_POLICY_SINGLE_SESSION) != 0; }
    uint32_t router_context_count() const { return requirements_.router_context; }
    uint32_t prompt_feature_count() const { return requirements_.prompt_features; }
    const std::string& architecture() const { return architecture_; }

    void begin_token(uint64_t token);
    void start_layer(int layer, const int32_t* ids, int k, const float* router_logits, const float* router_bias,
                     const float* router_context, const float* prompt_features);
    void note(int layer, int expert);
    void finish_layer(int layer);
    void reset();
    double score(int layer, int expert, int home);
    bool valid() const { return valid_; }
    const std::string& error() const { return error_; }

private:
    struct State;
    platform::DynLib library_;
    const BasaltExpertPolicyApiV1* api_ = nullptr;
    void* model_ = nullptr;
    std::unique_ptr<State> state_;
    ExpertPolicyRequirements requirements_;
    std::string architecture_;
    BasaltExpertPolicyLayer layer_{};
    bool valid_ = true;
    std::string error_;
};

}  // namespace basalt::core
