// src/audio/audio_kernels.cuh - CUDA kernels for the Gemma 4 USM Conformer audio encoder.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <limits>

namespace basalt::audio {

struct ClampRange {
    float lo = -std::numeric_limits<float>::infinity();
    float hi = std::numeric_limits<float>::infinity();
};

/// SSCP layer 0: Conv2d(1 -> 128, k=3x3, stride=2, pad=1, no bias) + LayerNorm(128, no bias) + ReLU.
/// mel: [F, 128] f32 -> out: [F1, 64, 128] f32 (F1 = (F + 1) / 2).
void launch_sscp_conv0(const float* mel, const float* w, const float* norm_w, float* out, int F, int F1, float eps,
                       cudaStream_t s);

/// SSCP layer 1: Conv2d(128 -> 32, k=3x3, stride=2, pad=1, no bias) + LayerNorm(32, no bias) + ReLU -> BF16 [T, 1024].
/// w: [9 taps][128 inputs][32 outputs].
/// in: [F1, 64, 128] f32 -> out_bf16: [T, 32 * 32] bf16 (T = (F1 + 1) / 2, layout (t, freq, ch)).
void launch_sscp_conv1(const float* in, const float* w, const float* norm_w, __nv_bfloat16* out_bf16, int F1, int T,
                       float eps, cudaStream_t s);

/// RMSNorm over 1024-wide rows with weight `w`, optional clamp, output BF16.
void launch_audio_rmsnorm_bf16(const float* x, const float* w, __nv_bfloat16* y, int T, float eps, ClampRange out_clamp,
                               cudaStream_t s);

/// Elementwise clamp -> SiLU -> clamp -> BF16 (FFN activation).
void launch_audio_silu_clamp(const float* g, __nv_bfloat16* y, size_t total, ClampRange in_clamp, ClampRange out_clamp,
                             cudaStream_t s);

/// x[t] += scale * rmsnorm(clamp(g[t], g_clamp), w) for 1024-wide rows.
void launch_audio_norm_res(float* x, const float* g, const float* w, int T, float eps, float scale, ClampRange g_clamp,
                           cudaStream_t s);

/// Local causal sliding-window attention (8 heads x 128, window context_left = 13, relative position bias, tanh softcap).
/// qkv: [T, 3072] f32 ([Q | K | V]), rel_k: [R, 1024] f32 (R = context_left), per_dim_scale: [128] softplus(per_dim_scale) f32.
/// Writes clamped BF16 [T, 1024] to `out_bf16`.
void launch_audio_local_attn(const float* qkv, const float* rel_k, const float* per_dim_scale, __nv_bfloat16* out_bf16, int T,
                             int context_left, float softcap, ClampRange q_clamp, ClampRange k_clamp, ClampRange v_clamp,
                             ClampRange out_clamp, cudaStream_t s);

/// GLU: glu_out[t, c] = clamp(g[t, c]) * sigmoid(clamp(g[t, cols + c])) for cols = 1024.
void launch_audio_glu(const float* g, float* glu_out, int T, int cols, ClampRange in_clamp, cudaStream_t s);

/// Causal depthwise Conv1d (kernel_size=5, left_pad=4) + RMSNorm(conv_norm_w) + SiLU + clamp -> BF16 [T, 1024].
void launch_audio_dwconv_norm_silu(const float* glu_in, const float* dw_w, const float* conv_norm_w, __nv_bfloat16* out_bf16,
                                   int T, int kernel_size, float eps, ClampRange out_clamp, cudaStream_t s);

/// x[i] += clamp(g[i], g_clamp)
void launch_audio_clamp_add(float* x, const float* g, size_t total, ClampRange g_clamp, cudaStream_t s);

/// In-place RMSNorm over 1024-wide float32 rows: x[t] = rmsnorm(x[t], w).
void launch_audio_rmsnorm_inplace(float* x, const float* w, int T, float eps, cudaStream_t s);

/// Cast float32 -> BF16.
void launch_audio_to_bf16(const float* x, __nv_bfloat16* y, size_t total, cudaStream_t s);

/// Add bias and unweighted RMSNorm over 1536-wide rows -> BF16 (embed_audio pre-projection norm).
void launch_audio_bias_rmsnorm_1536(const float* g, const float* bias, __nv_bfloat16* y, int T, float eps, cudaStream_t s);

}  // namespace basalt::audio
