// src/models/dory2/kernels/loop_ops.hpp - see loop_ops.cu: the elementwise steps around a conditioned sublayer and a loop.
//
// Rows are [rows][n] f32; vectors are [n] f32, one value a channel, constant for a (loops, loop) pair. A value depends
// on its own row alone, so the bits are the same for any split of the rows into calls.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::dory2 {

/// x = scale * x + shift; act (optional) gets bf16(x).
void cond_affine(float* x, const float* scale, const float* shift, int rows, int n, cudaStream_t stream,
                 uint16_t* act = nullptr);

/// x = v * x; act (optional) gets bf16(x).
void mul_rows(float* x, const float* v, int rows, int n, cudaStream_t stream, uint16_t* act = nullptr);

/// x = max(x, 0)^2; act (optional) gets bf16(x).
void relu_squared(float* x, int rows, int n, cudaStream_t stream, uint16_t* act = nullptr);

/// x = x + gate * y; a null gate is 1.
void gated_add(float* x, const float* y, const float* gate, int rows, int n, cudaStream_t stream);

/// out = a + b; act (optional) gets bf16(out).
void add_rows(const float* a, const float* b, float* out, int rows, int n, cudaStream_t stream,
              uint16_t* act = nullptr);

/// out = scale * normed + shift + mix * input; a null mix leaves the last term out. `normed` is the RMS norm of the loop's
/// input, `input` the input block's output; out may be `normed`.
void loop_entry(const float* normed, const float* input, const float* scale, const float* shift, const float* mix,
                float* out, int rows, int n, cudaStream_t stream);

/// state = state + exit * (sigmoid(logits) * alpha * (x - state)), alpha = softplus of the stored state_alpha.
void loop_exit(float* state, const float* x, const float* logits, const float* alpha, const float* exit, int rows, int n,
               cudaStream_t stream);

}  // namespace basalt::models::dory2
