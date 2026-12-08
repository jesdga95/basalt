// src/models/qwen4exp/cli/lora.hpp - the --lora loader: an adapter GGUF into the kernels' tables (kernels/lora.hpp).
//
// The two pure helpers are inline: the name parser and the per-module shapes are what a unit test checks without a
// GPU, an artifact or a real adapter.
#pragma once

#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace basalt::models::qwen4exp::cli {

/// "blk.<layer>.<module>.weight.lora_a|b" or "output.weight.lora_a|b" -> layer (-1 for output), module (kLora*),
/// is_a.  False when the tensor is not an adapter factor pair.
inline bool lora_parse_name(const std::string& name, int64_t& layer, int& module, bool& is_a) {
    if (name.rfind("output.weight.lora_", 0) == 0 && name.size() == 20) {
        const char ab = name.back();
        if (ab != 'a' && ab != 'b') return false;
        layer = -1;
        module = basalt::kernels::kLoraOutput;
        is_a = ab == 'a';
        return true;
    }
    if (name.rfind("blk.", 0) != 0) return false;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) return false;
    const std::string numeral = name.substr(4, dot - 4);
    if (!std::all_of(numeral.begin(), numeral.end(), [](char c) { return c >= '0' && c <= '9'; })) return false;
    const std::string suffix = name.substr(dot + 1);
    const size_t tail = suffix.rfind(".weight.lora_");
    if (tail == std::string::npos || tail == 0 || tail + 14 != suffix.size()) return false;
    const char ab = suffix.back();
    if (ab != 'a' && ab != 'b') return false;
    layer = std::atoll(numeral.c_str());
    module = basalt::kernels::lora_module_from_token(suffix.substr(0, tail));
    if (module == basalt::kernels::kLoraOutput) module = -1;   // output.weight has no blk.<layer> prefix
    is_a = ab == 'a';
    return true;   // parsed; module == -1 says unsupported target (the loader reports it)
}

/// The (in, out) a module's factor must have on this model; false for a module without a known shape here.
inline bool lora_expected_dims(const basalt::core::ModelGeometry& g, int module, int64_t& in, int64_t& out,
                               int64_t n_vocab = 0) {
    switch (module) {
    // attn_q's weight is [n_embd, 2 * n_head * head_dim]: each head's query followed by its gate, contiguous per head.
    case basalt::kernels::kLoraAttnQ: in = g.n_embd; out = 2 * g.n_head * g.head_dim; return true;
    case basalt::kernels::kLoraAttnK:
    case basalt::kernels::kLoraAttnV: in = g.n_embd; out = g.n_head_kv * g.head_dim; return true;
    case basalt::kernels::kLoraAttnOutput: in = g.n_head * g.head_dim; out = g.n_embd; return true;
    case basalt::kernels::kLoraSsmOut: in = g.ssm_value_dim; out = g.n_embd; return true;
    case basalt::kernels::kLoraAttnQkvGate:
        in = g.n_embd;
        out = g.ssm_conv_channels + g.ssm_value_dim;
        return true;
    case basalt::kernels::kLoraSsmBetaAlpha:
        in = g.n_embd;
        out = 2 * g.ssm_v_heads;
        return true;
    case basalt::kernels::kLoraFfnGateShexp:
    case basalt::kernels::kLoraFfnUpShexp:
        if (g.dense()) return false;
        in = g.n_embd;
        out = g.n_ff;
        return true;
    case basalt::kernels::kLoraFfnDownShexp:
        if (g.dense()) return false;
        in = g.n_ff;
        out = g.n_embd;
        return true;
    case basalt::kernels::kLoraOutput:
        if (n_vocab <= 0) return false;
        in = g.n_embd;
        out = n_vocab;
        return true;
    default: return false;
    }
}

/// --lora FILE[:SCALE]: load the one adapter the run applies.  `summary` is what INFO reports.
bool load_lora(const Options& o, const basalt::core::ModelGeometry& g, std::string& summary, std::string& err,
               int64_t n_vocab = 0);

}  // namespace basalt::models::qwen4exp::cli
