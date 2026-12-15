#include "model.hpp"

#include "basalt/expert_policy/abi.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <limits>

namespace {

using basalt::policy::gru_residual::RecurrentReuseModel;

void copy_error(char* output, size_t size, const std::string& message) {
    if (size == 0) return;
    std::strncpy(output, message.c_str(), size - 1);
    output[size - 1] = 0;
}

const BasaltExpertPolicyRequirements kRequirements{
    sizeof(BasaltExpertPolicyRequirements),
    BASALT_EXPERT_POLICY_ROUTER_CONTEXT | BASALT_EXPERT_POLICY_PROMPT_FEATURES | BASALT_EXPERT_POLICY_SCALAR_ONLY |
        BASALT_EXPERT_POLICY_SINGLE_SESSION,
    16, 56
};

const BasaltExpertPolicyRequirements* requirements() { return &kRequirements; }

void* create(const BasaltExpertPolicyConfig* config, char* error, size_t error_size) {
    if (!config || config->struct_size != sizeof(*config) || config->abi_version != BASALT_EXPERT_POLICY_ABI_VERSION ||
        !config->weights_path || !config->package_path || config->layers < 2 || config->layers > 40 || config->experts < 1) {
        copy_error(error, error_size, "invalid GRU residual configuration");
        return nullptr;
    }
    try {
        auto model = std::make_unique<RecurrentReuseModel>();
        std::string err;
        if (!model->load(config->weights_path, (int) config->layers, (int) config->experts, err)) {
            copy_error(error, error_size, err);
            return nullptr;
        }
        return model.release();
    } catch (const std::exception& e) {
        copy_error(error, error_size, e.what());
        return nullptr;
    }
}

void destroy(void* instance) { delete static_cast<RecurrentReuseModel*>(instance); }
void reset(void* instance) { static_cast<RecurrentReuseModel*>(instance)->reset(); }

int start_layer(void* instance, const BasaltExpertPolicyLayer* layer, char* error, size_t error_size) {
    if (!layer || layer->struct_size != sizeof(*layer) || !layer->selected ||
        (layer->router_context && layer->router_context_count != 16) ||
        (layer->prompt_features && layer->prompt_feature_count != 56)) {
        copy_error(error, error_size, "invalid GRU residual layer inputs");
        return 0;
    }
    auto* model = static_cast<RecurrentReuseModel*>(instance);
    model->start_layer((int) layer->layer, layer->selected, (int) layer->selected_count, nullptr, nullptr,
                       layer->router_context, layer->prompt_features);
    double common[128] = {};
    common[7] = std::log1p((double) (layer->token > 0 ? layer->token - 1 : 0));
    common[8] = layer->selected_jaccard;
    uint32_t count = 0;
    for (uint32_t i = 0; i < layer->selected_count; ++i) count += layer->selected[i] >= 0;
    common[9] = count / 6.0;
    common[15 + layer->layer] = 1.0;
    common[55] = 1.0;
    if (layer->router_context) std::copy(layer->router_context, layer->router_context + 16, common + 56);
    if (layer->prompt_features) std::copy(layer->prompt_features, layer->prompt_features + 56, common + 72);
    model->set_residual_common(common);
    return 1;
}

double score(void* instance, const BasaltExpertPolicyCandidate* candidate) {
    if (!candidate || candidate->struct_size != sizeof(*candidate) || !candidate->layer ||
        candidate->layer->layer >= 40) return std::numeric_limits<double>::quiet_NaN();
    const uint64_t token = candidate->layer->token;
    const double age = candidate->last_token == UINT64_MAX ? 1000 : token - candidate->last_token;
    double features[64] = {};
    features[0] = std::log1p(age);
    features[1] = candidate->last_token == UINT64_MAX ? 1.0 : 0.0;
    features[2] = std::log1p((double) candidate->previous_gap);
    features[3] = std::log1p(candidate->feature_heat32);
    features[4] = std::log1p(candidate->feature_heat256);
    features[5] = std::log1p((double) candidate->use_count);
    features[6] = candidate->profile_rank;
    features[7] = std::log1p((double) (token > 0 ? token - 1 : 0));
    features[8] = candidate->layer->selected_jaccard;
    uint32_t count = 0;
    for (uint32_t i = 0; i < candidate->layer->selected_count; ++i) count += candidate->layer->selected[i] >= 0;
    features[9] = count / 6.0;
    features[10] = candidate->gpu_copy != 0;
    features[11] = candidate->home == BASALT_EXPERT_POLICY_HOME_FILE;
    features[12] = candidate->home == BASALT_EXPERT_POLICY_HOME_RAM;
    features[13] = candidate->home == BASALT_EXPERT_POLICY_HOME_VRAM;
    features[14] = candidate->home == BASALT_EXPERT_POLICY_HOME_PEER;
    features[55] = 1.0;
    const double history[6] = {features[0] / 7, features[2] / 7, std::log1p(candidate->heat32) / 4,
                               std::log1p(candidate->heat256) / 6, features[5] / 6, features[1]};
    return static_cast<RecurrentReuseModel*>(instance)->score((int) candidate->layer->layer, (int) candidate->expert,
                                                             history, features);
}

const BasaltExpertPolicyApiV1 kApi{
    sizeof(BasaltExpertPolicyApiV1), BASALT_EXPERT_POLICY_ABI_VERSION, "gru-residual-v1",
    requirements, create, destroy, reset, start_layer, score
};

}  // namespace

extern "C" BASALT_EXPERT_POLICY_EXPORT const BasaltExpertPolicyApiV1* basalt_expert_policy_v1() { return &kApi; }
