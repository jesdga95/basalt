// src/kernels/cuda/exl3_act.cuh - the activation stages of the EXL3/STQ grouped expert calls: ActRef, the split
// activation writer and one item of the input, middle and output stages.  Device code only, shared between
// exl3_kernels.cu and the decode MoE peer's persistent kernel.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "exl3_codes.cuh"

#include "basalt/kernels/exl3_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

// The group whose entries [grp_start[g], grp_start[g + 1]) hold e, or -1.
__device__ __forceinline__ int group_of(const int32_t* __restrict__ grp_start, int ng, int e) {
    if (ng <= 0 || e < grp_start[0] || e >= grp_start[ng]) return -1;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (grp_start[mid] <= e) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// An activation as the tensor cores read it: per 128-value block a power-of-two scale s (the block's largest
// magnitude to [2^13, 2^14)), and v s = hi + lo as two fp16 values, so hi + lo carries about 22 bits of v.  Each
// 16-value tile is stored in mma B-fragment order: position 4 t + j holds input 2 t + {0, 1, 8, 9}[j].
}  // namespace
struct ActRef {
    __half* hi;
    __half* lo;
    float* inv;   // 1 / s per block
};
namespace {

__device__ __forceinline__ int frag_pos(int i) {   // the stored position of input i of a block
    const int r = i & 15, t = (r & 7) >> 1, j = (r & 1) + ((r >> 3) << 1);
    return (i & ~15) + 4 * t + j;
}

// Over a block of 128 threads: thread i's value v of block `blk` of row `row` (n values a row) into the split form.
// tx is the thread index of the calling block: its low 127 bits are the position in the 128-value block and `half`
// selects which of the block's halves (0 or 1) holds this item, so a 256-thread block can run two items at once
// (their smax slots are [4 half, 4 half + 4)); `active` false runs the barrier without writing (the other half's
// item).  A 128-thread caller passes half 0, active true.
__device__ __forceinline__ void split128(float v, float* smax, const ActRef& a, size_t row, int n, int blk, unsigned tx,
                                         int half = 0, bool active = true) {
    const unsigned t128 = tx & 127u;
    const int warp = t128 >> 5, lane = t128 & 31;
    float m = active ? fabsf(v) : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) smax[4 * half + warp] = m;
    __syncthreads();
    if (!active) return;
    const float* sm = smax + 4 * half;
    const float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    // amax = f 2^ex, f in [0.5, 1); the scales are powers of two built from the exponent bits.  A block below 2^-100
    // (zero, subnormal, or too small for 2^(14 - ex) to be finite) is stored as exact zeros.
    const bool live = amax >= 0x1p-100f;
    const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    const float s = live ? __uint_as_float((uint32_t) (127 + 14 - ex) << 23) : 0.f;
    const float x = v * s;
    const __half h = __float2half_rn(x);
    const size_t p = row * (size_t) n + (size_t) blk * kHad + frag_pos(t128);
    a.hi[p] = h;
    a.lo[p] = __float2half_rn(x - __half2float(h));
    if (t128 == 0) a.inv[row * (size_t) (n / kHad) + blk] = live ? __uint_as_float((uint32_t) (127 + ex - 14) << 23) : 0.f;
}

// One 128-value item of the input stage: entry e, matrix m (0 gate, 1 up), block b of n_embd; tx, sm and smax as
// split128 (sm holds 128 floats a half).
__device__ __forceinline__ void exl3_in_item(const unsigned long long* __restrict__ grp_ptr,
                                             const int32_t* __restrict__ ent_tok, const float* __restrict__ x, ActRef xa,
                                             size_t vec_off, const uint32_t* __restrict__ grp_vec_off, int n_embd,
                                             int n_ff, long long cap, const Exl3ExpertDesc* __restrict__ descs,
                                             const int32_t* __restrict__ ent_expert_ids,
                                             const int32_t* __restrict__ ent_dst, int e, int g, int m, int b, unsigned tx,
                                             float* sm, float* smax, bool active) {
    const int half = (int) (tx >> 7), t128 = (int) (tx & 127u), i = b * kHad + t128;
    float* smh = sm + half * 128;
    float v = 0.f;
    if (active) {
        size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
        if (descs) {
            const int ex = ent_expert_ids[ent_dst[e]];
            if (ex < 0) {
                active = false;
                vo = 0;
            } else {
                vo = (size_t) descs[ex].vec_off;
            }
        }
        if (active) {
            const __half* suh = (const __half*) (grp_ptr[g] + vo) + (m ? n_embd + n_ff : 0);
            v = x[(size_t) ent_tok[e] * n_embd + i] * __half2float(suh[i]);
        }
    }
    v = fwht128(v, smh, t128);
    split128(v, smax, xa, (size_t) m * cap + e, n_embd, b, tx, half, active);
}

// One 128-value item of the middle stage: entry e, block b of n_ff: h = H (suh_d * silu(g) * u), split, with
// g = H (gate inner) * svh_g and u = H (up inner) * svh_u; swiglu_limit caps g and clamps u when positive.
__device__ __forceinline__ void exl3_mid_item(const unsigned long long* __restrict__ grp_ptr,
                                              const float* __restrict__ gu, ActRef ha, size_t vec_off,
                                              const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff, long long cap,
                                              float swiglu_limit, const Exl3ExpertDesc* __restrict__ descs,
                                              const int32_t* __restrict__ ent_expert_ids,
                                              const int32_t* __restrict__ ent_dst, int e, int g, int b, unsigned tx,
                                              float* sm, float* smax, bool active, float gate_softcap = 0.f,
                                              float up_softcap = 0.f) {
    const int half = (int) (tx >> 7), t128 = (int) (tx & 127u), i = b * kHad + t128;
    float* smh = sm + half * 128;
    bool ok = active;
    size_t vo = 0;
    if (ok) {
        vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
        if (descs) {
            const int ex = ent_expert_ids[ent_dst[e]];
            if (ex < 0) ok = false;
            else vo = (size_t) descs[ex].vec_off;
        }
    }
    const __half* vec = ok ? (const __half*) (grp_ptr[g] + vo) : nullptr;
    float gv, uv;
    if (ok) {
        gv = fwht128(gu[(size_t) e * n_ff + i], smh, t128) * __half2float(vec[n_embd + i]);
        uv = fwht128(gu[((size_t) cap + e) * n_ff + i], smh, t128) * __half2float(vec[2 * n_embd + n_ff + i]);
        if (gate_softcap <= 0.f && swiglu_limit > 0.f) {
            gv = fminf(gv, swiglu_limit);
            uv = fmaxf(fminf(uv, swiglu_limit), -swiglu_limit);
        }
    } else {
        gv = fwht128(0.f, smh, t128);
        uv = fwht128(0.f, smh, t128);
    }
    float h;
    if (gate_softcap > 0.f) {
        const float sg = __fmul_rn(gate_softcap * tanhf(gv / gate_softcap), 1.f / (1.f + expf(-gv)));
        const float su = up_softcap > 0.f ? up_softcap * tanhf(uv / up_softcap) : uv;
        h = __fmul_rn(sg, su);
    } else {
        h = (gv / (1.f + expf(-gv))) * uv;
    }
    const float hv = fwht128(ok ? h * __half2float(vec[2 * (n_embd + n_ff) + i]) : 0.f, smh, t128);
    split128(hv, smax, ha, (size_t) e, n_ff, b, tx, half, ok);
}

// One 128-value item of the output stage: out[dst[e]] = H (down inner) * svh_d.
__device__ __forceinline__ void exl3_out_item(const unsigned long long* __restrict__ grp_ptr,
                                              const int32_t* __restrict__ ent_dst, const float* __restrict__ dn,
                                              float* __restrict__ out, size_t vec_off,
                                              const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff, int e, int g,
                                              int b, unsigned tx, float* sm, bool active,
                                              const Exl3ExpertDesc* __restrict__ descs = nullptr,
                                              const int32_t* __restrict__ ent_expert_ids = nullptr) {
    const int half = (int) (tx >> 7), t128 = (int) (tx & 127u), i = b * kHad + t128;
    float* smh = sm + half * 128;
    float v = 0.f;
    const __half* svh = nullptr;
    if (active) {
        size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
        if (descs) {
            const int ex = ent_expert_ids[ent_dst[e]];
            if (ex < 0) {
                active = false;
                vo = 0;
            } else {
                vo = (size_t) descs[ex].vec_off;
            }
        }
        if (active) {
            svh = (const __half*) (grp_ptr[g] + vo) + 2 * (n_embd + n_ff) + n_ff;
            v = dn[(size_t) e * n_embd + i];
        }
    }
    v = fwht128(v, smh, t128);
    if (active) out[(size_t) ent_dst[e] * n_embd + i] = v * __half2float(svh[i]);
}

}  // namespace
}  // namespace basalt::kernels
