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

/// Windows of 1 to kSmallBatch rows: NInfer's small-window MoE in four launches. One kernel dots the router's rows, the
/// shared expert's gate row (BF16) and its FP8 gate/up rows into the SwiGLU product; one picks the top kTopK (softmax over
/// the picked, the shared expert's sigmoid gate); then the routed gate/up and the routed down with the shared expert's
/// down fused in. A window of more than one row runs the routed products W4A4 on the input and product quantized to
/// NVFP4 with the layer's divisors; one row runs them on its BF16 rows.
constexpr int kSmallBatch = 16;

struct SmallLayer {
    const int32_t* slot = nullptr;                 ///< as Layer's
    float gate_up_divisor = 1.0f, down_divisor = 1.0f;
    const uint16_t* router = nullptr;              ///< BF16 [kExperts][kHidden]
    const uint16_t* shared_gate = nullptr;         ///< BF16 [kHidden]: the shared expert's sigmoid gate row
    const uint8_t* shared_gate_up = nullptr;       ///< E4M3 [2 * kWidth][kHidden]: gate rows, then up rows
    const uint16_t* shared_gate_up_scales = nullptr;   ///< BF16 [2 * kWidth]
    const uint8_t* shared_down = nullptr;          ///< E4M3 [kHidden][kWidth]
    const uint16_t* shared_down_scales = nullptr;  ///< BF16 [kHidden]
};

/// The small-window path's device scratch.
size_t small_scratch_bytes();

/// out [tokens][kHidden] (FP32) = the routed sum + the gated shared expert of x [tokens][kHidden] (FP32), with the routes
/// in ids / weight [tokens][kTopK]. 1 <= tokens <= kSmallBatch. `multiprocessors`: the device's count.
void small(const Arena& arena, const SmallLayer& layer, const float* x, int tokens, int32_t* ids, float* weight,
           float* out, void* scratch, int multiprocessors, void* stream);

/// A wide window's routes as NInfer's select_experts makes them, one warp a row: from the router's logits [tokens][ld]
/// (the first kExperts of a row) the top kTopK ids and their softmax weights, and beta [tokens] = sigmoid(gate[token]),
/// the shared expert's gate logit.
void select(const float* logits, int ld, const float* gate, int tokens, int32_t* ids, float* weight, float* beta,
            void* stream);

class Experts {
public:
    /// Encodes the tensor maps over `arena` and the scratch (`scratch_bytes(max_tokens)` bytes at `scratch`). False when
    /// the driver's tensor-map entry point is missing or a map does not encode.
    bool init(const Arena& arena, void* scratch, int max_tokens);
    /// The routed sum: over a token's ids [tokens][kTopK], weight [tokens][kTopK] times the expert's SwiGLU product of x
    /// [tokens][kHidden] (FP32 rows), kept in the scratch. kMinTokens < tokens <= max_tokens.
    void run(const Layer& layer, const float* x, int tokens, const int32_t* ids, const float* weight, void* stream) const;
    /// The last run's routed sum, FP32 [tokens][kHidden].
    const float* routed_sum() const;
    bool ready() const { return state_ != nullptr; }
    ~Experts();

private:
    struct State;
    State* state_ = nullptr;
};

}  // namespace basalt::kernels::nvf4
