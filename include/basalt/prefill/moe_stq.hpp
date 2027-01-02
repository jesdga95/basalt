// include/basalt/prefill/moe_stq.hpp - fused on-the-fly STQ-Trellis (PAIR1) inner-basis FP16->FP16 block-MMA
// MoE prefill kernels.
//
// Weights stay compressed in the expert blobs across all 36 PAIR1 formats (W16 n = 16..64 and W18 n = 44..64,
// including untied gate/up rates) with no intermediate dequantized weight buffer and no second weight rounding.
// Each routed activation is transformed into each expert's inner Hadamard-128 basis, scaled per 128-element block
// with power-of-two overflow guard (kExpShift = 6), multiplied directly via mma.m16n8k16.f16 with FP32 outer block
// folding across a fixed 4-warp K partition, and transformed back with fused SwiGLU. Every token row's output is
// 32-bit invariant to batch width and position across WS8/WS16/WS32/WS64.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::stq {

/// Maximum experts per batched launch.
constexpr int kMaxGroup = 32;
/// Default per-batch row cap keeping tile-major activation scratch compact and cache-resident.
constexpr int kCapRows = 2048;

/// Pre-resolved per-expert PAIR1 descriptor for one batched launch (supports tied or untied gate/up rates).
struct Expert {
    const uint8_t* blob = nullptr;
    uint32_t up_off = 0;
    uint32_t down_off = 0;
    uint32_t vec_off = 0;
    uint16_t g_n = 0;
    uint16_t u_n = 0;
    uint16_t d_n = 0;
    uint16_t pad = 0;
    uint32_t g_mult = 0, g_mask0 = 0, g_mask1 = 0, g_cw_mask = 0;
    uint32_t u_mult = 0, u_mask0 = 0, u_mask1 = 0, u_cw_mask = 0;
    uint32_t d_mult = 0, d_mask0 = 0, d_mask1 = 0, d_cw_mask = 0;
};

/// Build one `Expert` descriptor from PAIR1 type IDs (`cpu::stq_pair_supported`) and geometry `(n_embd, n_ff)`.
Expert make_expert(int g_type, int u_type, int d_type, int64_t n_embd, int64_t n_ff, const uint8_t* blob);

/// One batch of up to `kMaxGroup` experts (or slices of experts) whose total rows fit within `RunArgs::cap_rows`.
struct Batch {
    int n = 0;
    Expert ex[kMaxGroup] = {};
    int32_t row0[kMaxGroup] = {};     ///< absolute first row of each expert slice in `src_ids` / `dm` / `h_out`
    int32_t n_rows[kMaxGroup] = {};   ///< row count of each expert slice (sum <= cap_rows)
};

/// Scratch bytes required by `run()` for a batch of up to `cap_rows` rows and `max_group` experts.
size_t scratch_bytes(int64_t cap_rows, int max_group, int64_t n_embd, int64_t n_ff) noexcept;

/// Shared arguments for one batched STQ MoE prefill launch (gate+up -> SwiGLU -> down).
struct RunArgs {
    int64_t n_embd = 0;               ///< model embedding width (multiple of 128)
    int64_t n_ff = 0;                 ///< expert intermediate width (multiple of 128)
    int64_t cap_rows = kCapRows;      ///< row capacity the scratch buffer was sized for
    int max_group = kMaxGroup;        ///< expert capacity the scratch buffer was sized for
    const float* x = nullptr;         ///< [T, n_embd] FP32 token activations (mutually exclusive with x_f16)
    const uint16_t* x_f16 = nullptr;  ///< optional [T, n_embd] FP16 token activations (used when x == nullptr)
    const int32_t* src_ids = nullptr; ///< [rows_total] absolute row -> token index in `x`
    float* dm = nullptr;              ///< [rows_total, n_embd] FP32 output rows
    float* h_out = nullptr;           ///< optional [rows_total, n_ff] FP32 SwiGLU rows (for routed adapters)
    void* scratch = nullptr;          ///< device buffer of at least `scratch_bytes(...)` bytes
    float swiglu_limit = 0.0f;        ///< > 0: gate capped at limit, up clamped to [-limit, limit]
    float gate_softcap = 0.0f;        ///< > 0: SiTU-GLU gate softcap beta * tanh(g / beta) * sigmoid(g)
    float up_softcap = 0.0f;          ///< > 0 (with gate_softcap > 0): SiTU-GLU up softcap linear_beta * tanh(u / linear_beta)
};

/// Execute gate+up -> SwiGLU -> down for every expert slice in `b` on `stream`.
void run(const Batch& b, const RunArgs& a, void* stream);

}  // namespace basalt::prefill::stq
