// include/basalt/prefill/moe_iq.hpp - INT8 tensor-core MoE prefill for IQ/Q2_K/MXFP4 experts.
#pragma once

#include <cstddef>
#include <cstdint>

#include "basalt/ggml/ggml.h"

namespace basalt::prefill::iq {

constexpr int kTileRows = 128;
constexpr int kMaxExperts = 1024;

// Expert weight geometry within one contiguous [gate, up, down] blob per expert.
struct Geom {
    int gu_type = 0;         // GGML_TYPE_* for gate and up
    int d_type = 0;          // GGML_TYPE_* for down
    int n_embd = 0;          // multiple of 256
    int n_ff = 0;            // multiple of 256
    size_t up_off = 0;       // byte offset of up within expert blob
    size_t down_off = 0;     // byte offset of down within expert blob
    size_t gu_row = 0;       // row stride of gate / up in bytes
    size_t d_row = 0;        // row stride of down in bytes
    float clamp = 0.0f;      // > 0 clamps gate <= clamp and up in [-clamp, clamp]; <= 0 unclamped
};

// True when gu_type is a supported IQ/Q2_K format and d_type is IQ/Q2_K/MXFP4, dimensions are multiples of 256,
// n_expert fits within kMaxExperts, and the active device can run the INT8 tensor-core kernels.
bool supported(int gu_type, int d_type, int n_embd, int n_ff, int n_expert = 1);

// Multiply-adds an SM retires per cycle in run() for one weight format (measured on the architecture Basalt targets,
// at a long prompt chunk's rows per expert).
constexpr double format_macs_per_sm_cycle(int type) {
    switch (type) {
        case GGML_TYPE_IQ2_S: return 194;
        case GGML_TYPE_IQ2_XS: return 204;
        case GGML_TYPE_IQ3_S: return 258;
        case GGML_TYPE_IQ3_XXS: return 269;
        case GGML_TYPE_IQ2_XXS: return 281;
        case GGML_TYPE_IQ1_S: return 288;
        default: return 144;   // Q2_K, the slowest
    }
}

// The same for a whole expert: two of its three matrices are gate and up.
constexpr double macs_per_sm_cycle(int gu_type, int d_type) {
    return 3.0 / (2.0 / format_macs_per_sm_cycle(gu_type) + 1.0 / format_macs_per_sm_cycle(d_type));
}

// Device byte sizes for quantized activations (80 B per 64 elements) and grouping scratch.
size_t act_bytes(int64_t rows, int64_t cols);
size_t group_bytes(int64_t n_pairs, int n_expert);

// Device pointer to the total placed pair count written by group() inside `scratch`.
const int32_t* group_total_ptr(const void* scratch, int n_expert);

// Quantizes FP32 [rows, cols] into per-32-element INT8 activation blocks (cols must be a multiple of 64).
void quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream);

// Groups routed (token, slot) pairs on device against `blobs[0..n_expert-1]` (null entries are skipped).
// Writes per-pair output slot indices into `slot[0..n_pairs-1]` (offset by `*base_off` when non-null)
// and per-grouped-row token indices into `src`, plus tile metadata in `scratch`.
void group(const int32_t* ids, int64_t n_pairs, int k, int n_expert, const void* const* blobs, void* scratch,
           int32_t* slot, int32_t* src, const int32_t* base_off, void* stream);

// Builds tile metadata in `scratch` from host-grouped prefix sums `bounds[0..n_expert]`.
void group_from_bounds(const int32_t* bounds, int n_expert, void* scratch, void* stream);

// Runs gate+up projection with fused SwiGLU + INT8 requantization into `ha` (`act_bytes(n_pairs, g.n_ff)`).
// `blobs[e]` must be 2-byte aligned inside a buffer where `[round_down_16(blobs[e]), round_up_16(blobs[e] + blob_bytes))`
// is readable. When `gate_up()` overlaps a concurrent H2D copy of down weights, `blobs[e]` and `g.down_off` must be
// 16-byte aligned so trailing 16-byte `cp.async` loads do not read into the down region.
// `src` maps each grouped row to its token index in `xa`. Resets work counters for both `gate_up` and `down`.
void gate_up(const Geom& g, int n_expert, int64_t n_pairs, const void* const* blobs, void* scratch, const void* xa,
             const int32_t* src, void* ha, void* stream);

// Runs down projection reading quantized hidden activations `ha` from `gate_up()` and writing FP32 rows to `dm`
// (starting at row `*base_off` when non-null). May be separated from `gate_up()` by a stream wait on down-weight H2D.
void down(const Geom& g, int n_expert, int64_t n_pairs, const void* const* blobs, void* scratch, const void* ha,
          float* dm, const int32_t* base_off, void* stream);

// Convenience wrapper that executes `gate_up()` followed immediately by `down()` on `stream`.
void run(const Geom& g, int n_expert, int64_t n_pairs, const void* const* blobs, void* scratch, const void* xa,
         const int32_t* src, void* ha, float* dm, const int32_t* base_off, void* stream);

}  // namespace basalt::prefill::iq
