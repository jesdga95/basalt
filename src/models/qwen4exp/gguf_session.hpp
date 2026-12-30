#pragma once

#include "meta.hpp"
#include <cmath>

namespace basalt::models::qwen4exp {
struct GgufSessionConfig {
    static constexpr uint32_t vocab = 248320, context = 2048;
    static constexpr size_t state_size = 128 * 4096;
    static void validate(const GgufModel& model);
};

inline void GgufSessionConfig::validate(const GgufModel& model) {
    const auto error = validate_meta(model.meta());
    if (!error.empty()) throw std::runtime_error(error);
    core::ModelGeometry g;
    geometry_from_meta(model.meta(), g);
    if (g.n_layers != 40 || g.n_embd != 2048 || g.n_expert != 256 || g.n_expert_used != 8 ||
        g.idx_top_k < context || g.qsa_interval != 4 || !g.norm_topk || g.gdn_gate_silu)
        throw std::invalid_argument("unsupported Qwen4 GGUF configuration");
    const auto& md = model.meta().metadata();
    if (const auto* n = model.meta().get("qwen4exp.context_length"); n && n->u < context)
        throw std::invalid_argument("native Qwen4 requires at least 2048 context tokens");
    for (const char* key : {"qwen4exp.rope.freq_base", "qwen4exp.attention.layer_norm_rms_epsilon",
                            "qwen4exp.ple.ngram_size", "qwen4exp.ple.heads_per_ngram", "qwen4exp.ple.conv_kernel"})
        if (!md.contains(key)) throw std::invalid_argument(std::string("missing ") + key);
    const double epsilon = md.at("qwen4exp.attention.layer_norm_rms_epsilon").num();
    if (md.at("qwen4exp.rope.freq_base").num() != 1e7 || !std::isfinite(epsilon) || std::abs(epsilon - 1e-6) > 1e-12 ||
        md.at("qwen4exp.ple.ngram_size").u != 3 || md.at("qwen4exp.ple.heads_per_ngram").u != 8 ||
        md.at("qwen4exp.ple.conv_kernel").u != 4 || g.ple_layer != 1 || g.ple_dim != 128)
        throw std::invalid_argument("unsupported Qwen4 normalization, rotary or PLE configuration");
}

}  // namespace basalt::models::qwen4exp
