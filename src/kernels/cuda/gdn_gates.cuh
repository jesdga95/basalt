// src/kernels/cuda/gdn_gates.cuh - a DeltaNet layer's alpha and beta gates (gdn_window.cu).
#pragma once

#include "basalt/kernels/gdn_window.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {

// The lane's part of token t's two sums over NJ steps of 256 values. The paired path reads weights directly and limits
// unrolling to bound register use.
template<int NJ, bool Direct, class Weights>
__device__ __forceinline__ void ab_lane(const float4* xt, const Weights& weights, int lane, float& u, float& v) {
#pragma unroll (Direct ? 4 : NJ)
    for (int q = 0; q < NJ; ++q) {
        const int j = lane + 32 * q;
        const float4 xa = xt[2 * j], xb = xt[2 * j + 1];
        const uint4 w = weights[0][j], z = weights[1][j];
        u = fmaf(__uint_as_float(w.x << 16), xa.x, u); u = fmaf(__uint_as_float(w.x & 0xffff0000u), xa.y, u);
        u = fmaf(__uint_as_float(w.y << 16), xa.z, u); u = fmaf(__uint_as_float(w.y & 0xffff0000u), xa.w, u);
        u = fmaf(__uint_as_float(w.z << 16), xb.x, u); u = fmaf(__uint_as_float(w.z & 0xffff0000u), xb.y, u);
        u = fmaf(__uint_as_float(w.w << 16), xb.z, u); u = fmaf(__uint_as_float(w.w & 0xffff0000u), xb.w, u);
        v = fmaf(__uint_as_float(z.x << 16), xa.x, v); v = fmaf(__uint_as_float(z.x & 0xffff0000u), xa.y, v);
        v = fmaf(__uint_as_float(z.y << 16), xa.z, v); v = fmaf(__uint_as_float(z.y & 0xffff0000u), xa.w, v);
        v = fmaf(__uint_as_float(z.z << 16), xb.x, v); v = fmaf(__uint_as_float(z.z & 0xffff0000u), xb.y, v);
        v = fmaf(__uint_as_float(z.w << 16), xb.z, v); v = fmaf(__uint_as_float(z.w & 0xffff0000u), xb.w, v);
    }
}

// alpha and beta of `head` for token t: gdn_ab_multi_unrolled_kernel's two sums, one warp, side by side over one read
// of the token's activations. NJ: the rows' width / 256, or 0 for a.n_embd's (one of dec_gdn_rec_supported's), whose
// loops are unrolled for each width. Add: with a.ab_add, what an adapter adds to the two sums of value head gh.
template<int NJ, bool Direct = false, bool Add = false, class Weights>
__device__ __forceinline__ void ab_pair(const DecRecArgs& a, const Weights& weights, int t, int lane, float dt,
                                        float sa, float& alpha, float& beta, int gh = 0) {
    const float4* xt = reinterpret_cast<const float4*>(a.x + (size_t) t * a.n_embd);
    float u = 0.0f, v = 0.0f;
    if constexpr (NJ != 0) {
        ab_lane<NJ, Direct>(xt, weights, lane, u, v);
    } else {
        switch (a.n_embd / 256) {
            case 8: ab_lane<8, Direct>(xt, weights, lane, u, v); break;
            case 10: ab_lane<10, Direct>(xt, weights, lane, u, v); break;
            case 12: ab_lane<12, Direct>(xt, weights, lane, u, v); break;
            default: ab_lane<20, Direct>(xt, weights, lane, u, v); break;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        u += __shfl_xor_sync(0xffffffffu, u, o);
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    if constexpr (Add) {
        const float* add = a.ab_add + (size_t) t * 2 * a.h_v;
        u += add[gh];
        v += add[a.h_v + gh];
    }
    beta = 1.0f / (1.0f + __expf(-v));
    const float g = u + dt;
    const float sp = g > 20.0f ? g : log1pf(__expf(g));
    alpha = sp * sa;
}

}  // namespace basalt::kernels
