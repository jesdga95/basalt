#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::policy::gru_residual {

class RecurrentReuseModel {
public:
    bool load(const std::string& path, int layers, int experts, std::string& err);
    void reset();
    void set_residual_common(const double* features);
    void start_layer(int layer, const int32_t* ids, int k, const float* router_logits = nullptr, const float* router_bias = nullptr,
                     const float* router_context = nullptr, const float* prompt_features = nullptr);
    double score(int layer, int expert, const double* history, const double* raw_features = nullptr) const;
    size_t tensor_count() const { return tensor_count_; }
    bool uses_router_scores() const { return router_scores_; }
    bool uses_context() const { return context_; }
    bool uses_residual() const { return residual_; }

private:
    int layers_ = 0, experts_ = 0, width_ = 0, hidden_ = 0;
    size_t tensor_count_ = 0;
    bool router_scores_ = false, raw_bias_features_ = false, fixed_router_features_ = false;
    bool context_ = false, residual_ = false;
    float residual_scale_ = 0;
    std::vector<float> expert_, layer_, horizon_, initial_, wih_, whh_, bih_, bhh_;
    std::vector<float> query_weight_, query_bias_, history_weight_, reuse_bias_, router_reuse_, router_next_, router_mean_, router_std_;
    std::vector<float> context_input_, prompt_input_, context_mean_, context_std_, prompt_mean_, prompt_std_;
    std::vector<float> residual_input_, residual_input_bias_, residual_output_, residual_output_bias_, residual_scale_value_;
    std::vector<float> states_, pooled_, queries_, router_features_, probability_;
    std::vector<float> scratch_input_, scratch_a_, scratch_b_, scratch_query_;
    std::vector<float> scratch_context_, scratch_context_values_, residual_common_base_;
};

}  // namespace basalt::policy::gru_residual
