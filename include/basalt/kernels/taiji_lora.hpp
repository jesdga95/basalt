#pragma once

#include <cstdint>
#include <string>

namespace basalt::kernels {

// Taiji runtime lossless FP32 LoRA side-branch for QSA projections (TJLORA01).
// Env-var gated via BASALT_TAIJI_LORA=<path.tjlora> (and optional BASALT_TAIJI_LORA_SCALE=<float>).
// Zero runtime overhead when unset; 100% CUDA-Graph capture safe.

constexpr uint32_t kTaijiLoraProjQ = 0;
constexpr uint32_t kTaijiLoraProjV = 1;

bool taiji_lora_init_from_env(std::string& err);
bool taiji_lora_enabled() noexcept;
bool taiji_lora_has_layer(int64_t layer) noexcept;
bool taiji_lora_has(int64_t layer, uint32_t proj) noexcept;

void taiji_lora_apply_f32(int64_t layer, uint32_t proj,
                          const float* x, float* y,
                          int64_t T, int64_t in_dim, int64_t out_dim,
                          void* stream);

void taiji_lora_apply_f16_to_f32(int64_t layer, uint32_t proj,
                                 const uint16_t* x_f16, float* y_f32,
                                 int64_t T, int64_t in_dim, int64_t out_dim,
                                 void* stream);

void taiji_lora_apply_f16_to_bf16(int64_t layer, uint32_t proj,
                                  const uint16_t* x_f16, uint16_t* y_bf16,
                                  int64_t T, int64_t in_dim, int64_t out_dim,
                                  void* stream);

}  // namespace basalt::kernels
