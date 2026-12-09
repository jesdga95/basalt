// include/basalt/models/qwen4exp/kernels/pilora_l39.hpp
// Optional runtime FP32 low-rank adapter for Qwen4-35B-A3B QSA layer 39 (q_proj + v_proj),
// e.g. AtomicChat/Qwen4-35B-A3B-Pi-LoRA. Applied in full FP32 after quantized Q/V GEMMs
// so small RL deltas (rms ~2.4e-5) are not erased by INT8 per-row quantization.
#pragma once

#include <cstdint>
#include <string>
#include <cuda_runtime.h>

namespace basalt::kernels {

void pilora_l39_set_path(const std::string& path);
bool pilora_l39_enabled();
bool pilora_l39_active(int64_t layer);
bool pilora_l39_ensure_cuda(std::string& err);

// Decode paths: x is FP32 [T, dim_in], y is FP32 [T, out_dim]
void pilora_l39_apply_q_f32(int64_t layer, const float* x, float* y, int64_t dim_in, int64_t out_dim, int64_t T,
                            cudaStream_t s);
void pilora_l39_apply_v_f32(int64_t layer, const float* x, float* y, int64_t dim_in, int64_t out_dim, int64_t T,
                            cudaStream_t s);

// Prefill paths: x is FP16 (uint16_t) [T, dim_in], y is BF16 (uint16_t) or FP32 [T, out_dim]
void pilora_l39_apply_q_f16_to_bf16(int64_t layer, const uint16_t* x, uint16_t* y, int64_t dim_in, int64_t out_dim,
                                    int64_t T, cudaStream_t s);
void pilora_l39_apply_v_f16_to_bf16(int64_t layer, const uint16_t* x, uint16_t* y, int64_t dim_in, int64_t out_dim,
                                    int64_t T, cudaStream_t s);
void pilora_l39_apply_q_f16_to_f32(int64_t layer, const uint16_t* x, float* y, int64_t dim_in, int64_t out_dim,
                                   int64_t T, cudaStream_t s);
void pilora_l39_apply_v_f16_to_f32(int64_t layer, const uint16_t* x, float* y, int64_t dim_in, int64_t out_dim,
                                   int64_t T, cudaStream_t s);

}  // namespace basalt::kernels
