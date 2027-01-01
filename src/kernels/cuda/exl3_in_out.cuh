// src/kernels/cuda/exl3_in_out.cuh - the activation kernels of exl3_kernels.cu: the copies, the grouped expert input,
// middle and output stages with their kernels.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "exl3_act.cuh"

#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

__global__ void exl3_copy_kernel(const float* __restrict__ x, float* __restrict__ y, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i];
}

__global__ void exl3_copy_f4_kernel(const float4* __restrict__ x, float4* __restrict__ y, long long n4) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) y[i] = x[i];
}

// x[m][e] = H (suh_m * x[tok[e]]) for the gate (m = 0) and the up (m = 1) matrix of entry e's expert, split.
// Grid (2 n_embd / 128, cap), 128 threads.
__device__ __forceinline__ void exl3_in_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                              const unsigned long long* __restrict__ grp_ptr,
                                              const int32_t* __restrict__ grp_start,
                                              const int32_t* __restrict__ n_groups,
                                              const int32_t* __restrict__ ent_tok, const float* __restrict__ x, ActRef xa,
                                              size_t vec_off, const uint32_t* __restrict__ grp_vec_off, int n_embd,
                                              int n_ff, long long cap,
                                              const Exl3ExpertDesc* __restrict__ descs = nullptr,
                                              const int32_t* __restrict__ ent_expert_ids = nullptr,
                                              const int32_t* __restrict__ ent_dst = nullptr) {
    pdl_launch_dependents();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int nb = n_embd / kHad, m = bx / nb, b = bx % nb;
    exl3_in_item(grp_ptr, ent_tok, x, xa, vec_off, grp_vec_off, n_embd, n_ff, cap, descs, ent_expert_ids, ent_dst, e, g, m, b,
                 tx, sm, smax, true);
}

__global__ void __launch_bounds__(kHad) exl3_in_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_tok, const float* __restrict__ x,
                                                       ActRef xa, size_t vec_off,
                                                       const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff,
                                                       long long cap) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_in_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, ent_tok, x, xa,
                  vec_off, grp_vec_off, n_embd, n_ff, cap);
}

__global__ void __launch_bounds__(kHad) exl3_in_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent_tok,
                                                              const int32_t* __restrict__ ent_dst,
                                                              const int32_t* __restrict__ ent_expert_ids,
                                                              const Exl3ExpertDesc* __restrict__ descs,
                                                              const float* __restrict__ x, ActRef xa, int n_embd,
                                                              int n_ff, long long cap) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_in_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, ent_tok, x, xa,
                  0, nullptr, n_embd, n_ff, cap, descs, ent_expert_ids, ent_dst);
}

// h[e] = H (suh_d * silu(g) * u), split,  g = H (gate inner) * svh_g,  u = H (up inner) * svh_u.
// Grid (n_ff / 128, cap).  When swiglu_limit > 0: g capped at limit, u clamped to [-limit, limit].
__device__ __forceinline__ void exl3_mid_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                               const unsigned long long* __restrict__ grp_ptr,
                                               const int32_t* __restrict__ grp_start,
                                               const int32_t* __restrict__ n_groups, const float* __restrict__ gu,
                                               ActRef ha, size_t vec_off, const uint32_t* __restrict__ grp_vec_off,
                                               int n_embd, int n_ff, long long cap, float swiglu_limit,
                                               float gate_softcap = 0.f, float up_softcap = 0.f,
                                               const Exl3ExpertDesc* __restrict__ descs = nullptr,
                                               const int32_t* __restrict__ ent_expert_ids = nullptr,
                                               const int32_t* __restrict__ ent_dst = nullptr) {
    pdl_launch_dependents();
    pdl_wait();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    exl3_mid_item(grp_ptr, gu, ha, vec_off, grp_vec_off, n_embd, n_ff, cap, swiglu_limit, descs, ent_expert_ids, ent_dst,
                  e, g, bx, tx, sm, smax, true, gate_softcap, up_softcap);
}

__global__ void __launch_bounds__(kHad) exl3_mid_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups, const float* __restrict__ gu,
                                                        ActRef ha, size_t vec_off,
                                                        const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff,
                                                        long long cap, float swiglu_limit,
                                                        float gate_softcap, float up_softcap) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_mid_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, gu, ha,
                   vec_off, grp_vec_off, n_embd, n_ff, cap, swiglu_limit, gate_softcap, up_softcap);
}

__global__ void __launch_bounds__(kHad) exl3_mid_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_dst,
                                                               const int32_t* __restrict__ ent_expert_ids,
                                                               const Exl3ExpertDesc* __restrict__ descs,
                                                               const float* __restrict__ gu, ActRef ha, int n_embd,
                                                               int n_ff, long long cap, float swiglu_limit) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_mid_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, gu, ha,
                   0, nullptr, n_embd, n_ff, cap, swiglu_limit, 0.f, 0.f, descs, ent_expert_ids, ent_dst);
}

// Original-basis SwiGLU hidden rows h[e] = act(H(gate_inner)*svh_g, H(up_inner)*svh_u), written in place into gu[e]
// for adapter steps that run after exl3_expert_grouped*. Plain kernel (not on the hot unadapted path).
__device__ __forceinline__ void exl3_hidden_stage(unsigned bx, unsigned by, unsigned tx, float* sm,
                                                  const unsigned long long* __restrict__ grp_ptr,
                                                  const int32_t* __restrict__ grp_start,
                                                  const int32_t* __restrict__ n_groups, float* __restrict__ gu,
                                                  size_t vec_off, const uint32_t* __restrict__ grp_vec_off,
                                                  int n_embd, int n_ff, long long cap, float swiglu_limit,
                                                  float gate_softcap = 0.f, float up_softcap = 0.f,
                                                  const Exl3ExpertDesc* __restrict__ descs = nullptr,
                                                  const int32_t* __restrict__ ent_expert_ids = nullptr,
                                                  const int32_t* __restrict__ ent_dst = nullptr) {
    const int e = (int) by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
    if (descs) {
        const int ex = ent_expert_ids[ent_dst[e]];
        if (ex < 0) return;
        vo = (size_t) descs[ex].vec_off;
    }
    const int t128 = (int) tx;
    const int i = (int) bx * kHad + t128;
    const __half* vec = (const __half*) (grp_ptr[g] + vo);
    float gv = fwht128(gu[(size_t) e * n_ff + i], sm, t128) * __half2float(vec[n_embd + i]);
    float uv = fwht128(gu[((size_t) cap + e) * n_ff + i], sm, t128) * __half2float(vec[2 * n_embd + n_ff + i]);
    if (gate_softcap <= 0.f && swiglu_limit > 0.f) {
        gv = fminf(gv, swiglu_limit);
        uv = fmaxf(fminf(uv, swiglu_limit), -swiglu_limit);
    }
    float h;
    if (gate_softcap > 0.f) {
        const float sg = __fmul_rn(gate_softcap * tanhf(gv / gate_softcap), 1.f / (1.f + expf(-gv)));
        const float su = up_softcap > 0.f ? up_softcap * tanhf(uv / up_softcap) : uv;
        h = __fmul_rn(sg, su);
    } else {
        h = (gv / (1.f + expf(-gv))) * uv;
    }
    gu[(size_t) e * n_ff + i] = h;
}

__global__ void __launch_bounds__(kHad) exl3_hidden_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups, float* __restrict__ gu,
                                                           size_t vec_off, const uint32_t* __restrict__ grp_vec_off,
                                                           int n_embd, int n_ff, long long cap, float swiglu_limit,
                                                           float gate_softcap, float up_softcap) {
    __shared__ float sm[kHad];
    exl3_hidden_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, grp_ptr, grp_start, n_groups, gu,
                      vec_off, grp_vec_off, n_embd, n_ff, cap, swiglu_limit, gate_softcap, up_softcap);
}

__global__ void __launch_bounds__(kHad) exl3_hidden_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                  const int32_t* __restrict__ grp_start,
                                                                  const int32_t* __restrict__ n_groups,
                                                                  const int32_t* __restrict__ ent_dst,
                                                                  const int32_t* __restrict__ ent_expert_ids,
                                                                  const Exl3ExpertDesc* __restrict__ descs,
                                                                  float* __restrict__ gu, int n_embd, int n_ff,
                                                                  long long cap, float swiglu_limit) {
    __shared__ float sm[kHad];
    exl3_hidden_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, grp_ptr, grp_start, n_groups, gu,
                      0, nullptr, n_embd, n_ff, cap, swiglu_limit, 0.f, 0.f, descs, ent_expert_ids, ent_dst);
}

// out[dst[e]] = H (down inner) * svh_d.  Grid (n_embd / 128, cap).
__device__ __forceinline__ void exl3_out_stage(unsigned bx, unsigned by, unsigned tx, float* sm,
                                               const unsigned long long* __restrict__ grp_ptr,
                                               const int32_t* __restrict__ grp_start,
                                               const int32_t* __restrict__ n_groups,
                                               const int32_t* __restrict__ ent_dst, const float* __restrict__ dn,
                                               float* __restrict__ out, size_t vec_off,
                                               const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff,
                                               const Exl3ExpertDesc* __restrict__ descs = nullptr,
                                               const int32_t* __restrict__ ent_expert_ids = nullptr) {
    pdl_wait();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    exl3_out_item(grp_ptr, ent_dst, dn, out, vec_off, grp_vec_off, n_embd, n_ff, e, g, bx, tx, sm, true, descs,
                  ent_expert_ids);
}

__global__ void __launch_bounds__(kHad) exl3_out_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_dst, const float* __restrict__ dn,
                                                        float* __restrict__ out, size_t vec_off,
                                                        const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff) {
    __shared__ float sm[kHad];
    exl3_out_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, grp_ptr, grp_start, n_groups, ent_dst, dn, out,
                   vec_off, grp_vec_off, n_embd, n_ff);
}

__global__ void __launch_bounds__(kHad) exl3_out_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_dst,
                                                               const int32_t* __restrict__ ent_expert_ids,
                                                               const Exl3ExpertDesc* __restrict__ descs,
                                                               const float* __restrict__ dn, float* __restrict__ out,
                                                               int n_embd, int n_ff) {
    __shared__ float sm[kHad];
    exl3_out_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, grp_ptr, grp_start, n_groups, ent_dst, dn, out,
                   0, nullptr, n_embd, n_ff, descs, ent_expert_ids);
}

}  // namespace
}  // namespace basalt::kernels
