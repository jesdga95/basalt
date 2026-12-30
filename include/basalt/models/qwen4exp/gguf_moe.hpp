#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/ggml/ggml.h"

#include <array>
#include <span>

namespace basalt::models::qwen4exp {

// Host placement for the routed and shared experts. The model owns the mapped bytes.
class GgufMoe {
public:
    struct Route {
        std::array<int, 8> ids;
        std::array<float, 8> weights;
    };
    GgufMoe(const GgufModel& model, unsigned layer);
    std::array<float, 256> logits(std::span<const float, 2048> input) const;
    static Route route(std::span<const float, 256> logits);
    // Accumulate the shared contribution into a separate zeroed buffer or the routed output.
    Route experts(std::span<const float, 2048> input, std::span<float, 2048> routed,
                  std::span<float, 2048> shared) const;
    Route forward(std::span<const float, 2048> input, std::span<float, 2048> output) const;

private:
    struct Matrix {
        const uint8_t* data;
        ggml_to_float_t decode;
        size_t width, rows, stride;
        void project(size_t expert, const float* x, float* out) const;
    };
    struct Expert {
        Matrix gate, up, down;
        void add(size_t expert, const float* x, float weight, float* out) const;
    };
    Matrix router_, shared_gate_;
    Expert routed_, shared_;
};

}  // namespace basalt::models::qwen4exp
