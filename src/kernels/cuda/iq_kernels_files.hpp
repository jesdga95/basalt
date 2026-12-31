// src/kernels/cuda/iq_kernels_files.hpp - what the files behind include/basalt/kernels/iq_kernels.hpp share: iq_kernels.cu
// (the q8_1 rows and the grouped experts), iq_grouped_down.cu (their down rows) and iq_mmvq.cu (dense products, embedding
// rows and dequantizers).
#pragma once

#include "basalt/kernels/cuda_launch.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::iq_files {

/// A grouped call's down rows by the row kernels of type L.d_type (hq: its q8_1 activations) on a grid of 8-, 16- or 32-row
/// blocks by block rows of groups. dep: as a programmatic dependent. old_kernels, v1: iq_set_old_kernels,
/// native_grouped_set_v1.
void grouped_down(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                  const int32_t* n_groups, const int32_t* ent_dst, const void* hq, const NativeExpertLayout& L, float* out,
                  bool dep, bool old_kernels, bool v1);

/// Q5_1 block-diagonal products from contiguous [token][head] Q8_1 rows.
void q5_1_heads(const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int heads, int tokens, void* stream);

void load_experts();
void load_grouped_down();
void load_mmvq();
/// A mixed layer's gate rows by the gate type, up rows by the up type, as two format-correct grouped projections.
void load_mixed_gu();
bool grouped_gu_side(int type, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                     const int32_t* n_groups, const int32_t* ent_tok, const void* x_q8_1, const NativeExpertLayout& L,
                     bool up_side, float* gate, float* up);
/// Every entry point that launches starts with this.
inline void load_modules() { cuda_launch::load_together<load_experts, load_grouped_down, load_mmvq, load_mixed_gu>(); }

}  // namespace basalt::kernels::iq_files
