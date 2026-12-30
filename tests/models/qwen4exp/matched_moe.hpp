#pragma once

#include "basalt/models/qwen4exp/gguf_moe.hpp"

namespace basalt::models::qwen4exp {

namespace matched {
// One activation shared by all independent Q8_0 mixer rows.
void mixer_gate(const uint8_t* weights, std::span<const float, 256> input, std::span<float, 8192> output);
void mixer_down(const uint8_t* weights, std::span<const float, 8192> input, std::span<float> output);
}

// CPU reference arithmetic for the parity fixture. The GGUF mapping owns all matrix data.
class MatchedMoe {
public:
    using Route = GgufMoe::Route;

    MatchedMoe(const GgufModel& model, unsigned layer);
    using Rows = std::array<std::array<float, 2048>, 9>;
    struct Batch {
        virtual bool has(unsigned id) const = 0;
        virtual unsigned limit() const = 0;
        virtual void run(const Route& route, std::span<const unsigned> indices,
                         const float* input, Rows& output) = 0;
        virtual ~Batch() = default;
    };
    struct Placement;
    Route forward(std::span<const float, 2048> input, std::span<float, 2048> output, bool prefill,
                  Placement* placement = nullptr, Batch* batch = nullptr) const;

    struct Matrix {
        const uint8_t* data;
        const ggml_type_traits_cpu* traits;
        size_t width, rows, stride;
        ggml_type type;
        void project(size_t expert, const float* x, float* out, bool prefill = false) const;
    };
    struct Expert {
        Matrix gate, up, down;
        void evaluate(size_t expert, const float* x, float* out, Placement* placement = nullptr) const;
    };

    struct Placement {
        virtual bool on_device(size_t expert) = 0;
        virtual void project(const Matrix& matrix, size_t expert, unsigned op, const float* x, float* out) = 0;
        virtual ~Placement() = default;
    };
    const Expert& routed() const { return routed_; }

private:
    Matrix router_, shared_gate_;
    Expert routed_, shared_;
};

}  // namespace basalt::models::qwen4exp
