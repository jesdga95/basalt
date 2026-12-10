// basalt/models/qwen4exp/decode/dense_mlp_planes.hpp - a dense model's MLP held as NVFP4 planes (nvfp4_planes.hpp, the
// pack's `--mlp-nvfp4`): the decode rows' products on the shared window gemm (BF16 activations), a prompt chunk's on the
// shared FP4 dense products (FP4 activations), as the dense stack runs its own.
//
//   out = scale_down * down(silu(scale_gate * gate x) * (scale_up * up x))
//
// Gate and up are one product with the SwiGLU epilogue, which leaves h as BF16 rows for the down product.
#pragma once

#include "basalt/core/weights.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::core {

/// One layer's three matrices and their device FP32 scales.
struct DenseMlpPlanes {
    const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
    const float *s_gate = nullptr, *s_up = nullptr, *s_down = nullptr;
    int64_t n_embd = 0, n_ff = 0;
};

/// The layer's MLP as planes: true and `out` filled when its three matrices are NVFP4_PLANES; false with `err` empty
/// when they are another form, false with `err` when they are planes but a scale or a shape is wrong.
bool dense_mlp_planes(const LayerView& v, int64_t n_embd, int64_t n_ff, DenseMlpPlanes& out, std::string& err);

/// The decode products' buffers for up to `max_rows` rows: x's BF16 rows, h's BF16 rows and the gemm's split-K
/// workspace (its tickets zero before the first product; each product leaves them zero).
struct DenseMlpWindowBuffers {
    void* act = nullptr;
    void* h16 = nullptr;
    basalt::kernels::wgemm::Workspace ws;
};
struct DenseMlpWindowNeed {
    std::size_t act_bytes = 0, h16_bytes = 0, partial_floats = 0, tickets = 0;
};
DenseMlpWindowNeed dense_mlp_window_need(int64_t n_embd, int64_t n_ff, int max_rows);

/// out[t * n_embd + i] for rows t < T of x ([T][n_embd] FP32): a row's bits do not depend on T or on the other rows.
void dense_mlp_window(const DenseMlpPlanes& w, const float* x, int T, float* out, const DenseMlpWindowBuffers& b,
                      void* stream);

/// A prompt chunk's buffers: FP4 activation planes for the wider of n_embd and n_ff, the tokens' scales, h's BF16 rows
/// and their largest |value| (fp4_dense's sizes and alignment).
std::size_t dense_mlp_chunk_act_bytes(int64_t n_embd, int64_t n_ff, int64_t tokens);

/// out[t * n_embd + i] (BF16) for tokens t < T of x ([T][n_embd] FP32).
void dense_mlp_chunk(const DenseMlpPlanes& w, const float* x, int64_t T, uint16_t* out, void* act, float* gs,
                     uint16_t* h16, float* hmax, void* stream);

}  // namespace basalt::core
