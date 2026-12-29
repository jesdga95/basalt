// src/models/museglimmer/ablation.hpp - OpenUncensored directional ablation edit file (.safetensors) for Muse Glimmer:
// per-layer attention and MLP unit directions V.layers.<l>.{attn,mlp}.V and strengths V.layers.<l>.{attn,mlp}.s,
// validated against the model geometry before any GPU memory is allocated.
#pragma once

#include <string>
#include <vector>

namespace basalt::models::museglimmer {

struct AblationLayer {
    std::vector<float> attn;   ///< unit FP32 vector [n_embd], empty when attention ablation is inactive
    float attn_scale = 0.0f;
    std::vector<float> mlp;    ///< unit FP32 vector [n_embd], empty when MLP ablation is inactive
    float mlp_scale = 0.0f;
};

struct AblationBank {
    std::vector<AblationLayer> layers;
    std::string recipe;        ///< optional __metadata__.recipe string from the safetensors header
    int attn_active = 0;
    int mlp_active = 0;
};

/// Reads and validates an OpenUncensored ablation safetensors file for a model with `n_layers` layers of width `n_embd`.
/// Active directions are normalized to unit length in double precision. Returns false with `err` on any malformed file,
/// shape/dtype mismatch, non-finite value, or zero active sublayers.
bool load_ablation_file(const std::string& path, int n_layers, int n_embd, AblationBank& out, std::string& err);

}  // namespace basalt::models::museglimmer
