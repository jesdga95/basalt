#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define BASALT_EXPERT_POLICY_EXPORT __declspec(dllexport)
#else
#define BASALT_EXPERT_POLICY_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define BASALT_EXPERT_POLICY_ABI_VERSION 1u
#define BASALT_EXPERT_POLICY_ENTRY "basalt_expert_policy_v1"

enum BasaltExpertPolicyInput {
    BASALT_EXPERT_POLICY_ROUTER_SCORES = 1u << 0,
    BASALT_EXPERT_POLICY_ROUTER_CONTEXT = 1u << 1,
    BASALT_EXPERT_POLICY_PROMPT_FEATURES = 1u << 2,
    BASALT_EXPERT_POLICY_SCALAR_ONLY = 1u << 3,
    BASALT_EXPERT_POLICY_SINGLE_SESSION = 1u << 4
};

enum BasaltExpertPolicyHome {
    BASALT_EXPERT_POLICY_HOME_VRAM = 0,
    BASALT_EXPERT_POLICY_HOME_PEER = 1,
    BASALT_EXPERT_POLICY_HOME_RAM = 2,
    BASALT_EXPERT_POLICY_HOME_FILE = 3
};

typedef struct BasaltExpertPolicyConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* weights_path;
    const char* package_path;
    uint32_t layers;
    uint32_t experts;
} BasaltExpertPolicyConfig;

typedef struct BasaltExpertPolicyLayer {
    uint32_t struct_size;
    uint64_t token;
    uint32_t layer;
    const int32_t* selected;
    uint32_t selected_count;
    double selected_jaccard;
    const float* router_logits;
    const float* router_bias;
    const float* router_context;
    uint32_t router_context_count;
    const float* prompt_features;
    uint32_t prompt_feature_count;
} BasaltExpertPolicyLayer;

typedef struct BasaltExpertPolicyCandidate {
    uint32_t struct_size;
    const BasaltExpertPolicyLayer* layer;
    uint32_t expert;
    uint32_t home;
    uint64_t last_token;
    uint64_t previous_gap;
    uint64_t use_count;
    double heat32;
    double heat256;
    double feature_heat32;
    double feature_heat256;
    double profile_rank;
    uint32_t gpu_copy;
} BasaltExpertPolicyCandidate;

typedef struct BasaltExpertPolicyRequirements {
    uint32_t struct_size;
    uint32_t inputs;
    uint32_t router_context_count;
    uint32_t prompt_feature_count;
} BasaltExpertPolicyRequirements;

typedef struct BasaltExpertPolicyApiV1 {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* architecture;
    const BasaltExpertPolicyRequirements* (*requirements)(void);
    void* (*create)(const BasaltExpertPolicyConfig* config, char* error, size_t error_size);
    void (*destroy)(void* model);
    void (*reset)(void* model);
    int (*start_layer)(void* model, const BasaltExpertPolicyLayer* layer, char* error, size_t error_size);
    double (*score)(void* model, const BasaltExpertPolicyCandidate* candidate);
} BasaltExpertPolicyApiV1;

#ifdef __cplusplus
}
#endif
