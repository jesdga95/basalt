// include/basalt/kernels/expert_nvf4.hpp - a wide decode window's routed experts as W4A4 block-scaled NVFP4 products
// (mma kind::mxf4nvf4), hidden 2048, width 512, 256 experts, 8 a token: NInfer's grouped TMA expert kernel over the
// pack's in-place NVFP4 blobs (moe_ffn.hpp) in the VRAM expert arena.
//
// The activations are quantized once from their FP32 rows: per 16 values one UE4M3 scale e4m3(divisor * max / 6) and
// E2M1 codes of value * divisor / scale, with one calibrated FP32 divisor per layer for the gate/up input and one for
// the down input (the SwiGLU product, quantized in the gate/up epilogue). The routed sum is accumulated in FP32 with the
// routing weights, and the layer's output is that sum plus the shared expert's row.
//
// Adapted from NInfer (Neroued and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::nvf4 {

constexpr int kHidden = 2048, kWidth = 512, kExperts = 256, kTopK = 8;
/// windows of more rows than this take the grouped kernels
constexpr int kMinTokens = 16;

/// The device scratch of windows up to `max_tokens` rows.
size_t scratch_bytes(int max_tokens);

/// The arena: blobs (moe_ffn.hpp layout) at whole `unit`s (a multiple of 16 bytes) from `base`, the last starting
/// before unit `units`.
struct Arena {
    const uint8_t* base = nullptr;
    int64_t unit = 0, units = 0;
};

/// One layer: `slot` [kExperts] (device) where each expert's blob starts in the arena, in units, and its calibrated
/// divisors.
struct Layer {
    const int32_t* slot = nullptr;
    float gate_up_divisor = 1.0f, down_divisor = 1.0f;
};

class Experts {
public:
    /// Encodes the tensor maps over `arena` and the scratch (`scratch_bytes(max_tokens)` bytes at `scratch`). False when
    /// the driver's tensor-map entry point is missing or a map does not encode.
    bool init(const Arena& arena, void* scratch, int max_tokens);
    /// The routed sum: over a token's ids [tokens][kTopK], weight [tokens][kTopK] times the expert's SwiGLU product of x
    /// [tokens][kHidden] (FP32 rows), kept in the scratch. kMinTokens < tokens <= max_tokens.
    void run(const Layer& layer, const float* x, int tokens, const int32_t* ids, const float* weight, void* stream) const;
    /// out [tokens][kHidden] = the last run's routed sum + shared [tokens][kHidden].
    void finish(const float* shared, float* out, int tokens, void* stream) const;
    bool ready() const { return state_ != nullptr; }
    ~Experts();

private:
    struct State;
    State* state_ = nullptr;
};

}  // namespace basalt::kernels::nvf4
