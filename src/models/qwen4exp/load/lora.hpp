#pragma once

#include "basalt/core/lora.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/model/multi_gpu.hpp"

namespace basalt::models::qwen4exp {

inline bool validate_lora_gpu(size_t adapters, const model::GpuCards& gpus, std::string& err) {
    if (!adapters || (gpus.mode == program::GpuMode::One && gpus.cards.size() == 1)) return true;
    err = "--lora needs a single GPU; multi-GPU, layer split and peer prompt split are unsupported";
    return false;
}

inline bool validate_lora_target(const core::LoraPair& pair, const core::WeightRef* ref, std::string& err) {
    if (!ref || !ref->native_data) {
        err = "unknown or non-NativeDense LoRA target " + pair.target;
        return false;
    }
    if (ref->native_type != GGML_TYPE_Q6_K && ref->native_type != GGML_TYPE_Q8_0) {
        err = "unsupported NativeDense type for LoRA target " + pair.target + " (requires Q6_K or Q8_0)";
        return false;
    }
    const int width = ref->native_type == GGML_TYPE_Q6_K ? 256 : 32;
    if (ref->ne0 != pair.a.ne0 || ref->ne1 != pair.b.ne1 || ref->ne0 % width) {
        err = "incompatible LoRA shape for " + pair.target + ": base ["
            + std::to_string(ref->ne0) + ", " + std::to_string(ref->ne1) + "], adapter ["
            + std::to_string(pair.a.ne0) + ", " + std::to_string(pair.b.ne1) + "]";
        return false;
    }
    return true;
}

} // namespace basalt::models::qwen4exp
