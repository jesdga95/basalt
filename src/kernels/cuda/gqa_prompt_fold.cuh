// src/kernels/cuda/gqa_prompt_fold.cuh - a prompt's rows of the plain decode attention in one kernel: no partials in
// memory, the bits of decode_mma_kernel followed by the folding merge (decode_merge_kernel with Fold).
#pragma once

#include "gqa_decode.cuh"
#include "gqa_mma.cuh"
#include "gqa_prompt_common.cuh"

#include "basalt/kernels/kv_cells.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

// Block (row tile, KV head): 16 NW of the window's (row, head) pairs of the KV group, warp w the rows 16 w .. 16 w + 15.
// It walks the decode's splits in order and each split's chunks in order, with the decode's arithmetic per chunk; a
// finished split is folded into the row's totals by fold_split's rule. The next chunk's K and V arrive by cp.async
// while this one is computed.
template <int WD, int NW>
struct FoldSmem {
    __half q[16 * NW][WD + 8];
    __half k[2][CHUNK][WD + 8];
    __half v[2][CHUNK][WD + 8];
};

template <int WD, int NW>
__global__ void __launch_bounds__(NW * 32) prompt_fold_kernel(const float* q, const __half* kc, const __half* vc, int n_head,
                                                              int n_kv, int64_t pos0, int T, int gx, float scale, float* out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    FoldSmem<WD, NW>& sm = *reinterpret_cast<FoldSmem<WD, NW>*>(smem_raw);
    pdl_launch_dependents();
    pdl_wait();
    constexpr int R = 16 * NW, NT = WD / 8, NC = CHUNK / 8;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3;
    const int G = n_head / n_kv, kvh = blockIdx.y, M = T * G;
    const int m0 = (int) (gridDim.x - 1 - blockIdx.x) * R;   // the longest rows first
    const int64_t hi_max = pos0 + (min(m0 + R, M) - 1) / G + 1;
    const int ma = m0 + 16 * warp + g, mb = ma + 8;          // this thread's two rows
    const int64_t hia = ma < M ? pos0 + ma / G + 1 : 0, hib = mb < M ? pos0 + mb / G + 1 : 0;

    for (int i = tid; i < R * WD; i += NW * 32) {
        const int r = i / WD, d = i - r * WD, m = m0 + r;
        const float x = m < M ? q[((int64_t) (m / G) * n_head + kvh * G + m % G) * WD + d] * scale : 0.0f;
        sm.q[r][d] = __float2half_rn(x);
    }
    const auto stage = [&](int buf, int64_t c0) {
        for (int i = tid; i < CHUNK * NT; i += NW * 32) {
            const int r = i / NT, d = (i - r * NT) * 8;
            const bool ok = c0 + r < hi_max;
            const int64_t cell = ok ? c0 + r : 0;
            cp16(&sm.k[buf][r][d], kv_head(kc, 0, cell, n_kv, kvh, WD) + d, ok);
            cp16(&sm.v[buf][r][d], kv_head(vc, 0, cell, n_kv, kvh, WD) + d, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    const auto arrived = [&]() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); };

    float acc[NT][4], tot[NT][4];                                   // the split's P V, the row's fold
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[n][e] = tot[n][e] = 0.0f;
    float rm[2] = {kNeg, kNeg}, rl[2] = {0.0f, 0.0f}, tm[2] = {kNeg, kNeg}, tl[2] = {0.0f, 0.0f};

    int b = 0, chunk = 0, buf = 0;
    stage(0, 0);
    arrived();
    __syncthreads();
    for (;;) {
        int nb = b, nchunk = chunk + gx;
        if ((int64_t) nchunk * CHUNK >= hi_max) nchunk = nb = b + 1;
        const bool more = nb < gx && (int64_t) nchunk * CHUNK < hi_max;
        if (more) stage(buf ^ 1, (int64_t) nchunk * CHUNK);
        const int64_t c0 = (int64_t) chunk * CHUNK;

        // S = Q K^T: s[nc] the cells 8 nc + 2 c + e of row a (0, 1) and row b (2, 3)
        float s[NC][4];
#pragma unroll
        for (int nc = 0; nc < NC; ++nc) s[nc][0] = s[nc][1] = s[nc][2] = s[nc][3] = 0.0f;
#pragma unroll
        for (int k = 0; k < WD; k += 16) {
            unsigned a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &sm.q[16 * warp + (lane & 15)][k + (lane >> 4) * 8]);
#pragma unroll
            for (int nc = 0; nc < NC; ++nc) {
                unsigned b0, b1;
                ldsm_x2(b0, b1, &sm.k[buf][nc * 8 + (lane & 7)][k + ((lane >> 3) & 1) * 8]);
                mma16816(s[nc], a0, a1, a2, a3, b0, b1);
            }
        }
        // the online softmax of decode_mma_kernel's two-tile path: the same terms in the same order
        float mx[2] = {kNeg, kNeg};
#pragma unroll
        for (int nc = 0; nc < NC; ++nc)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int64_t pos = c0 + nc * 8 + 2 * c + e;
                s[nc][e] = pos < hia ? s[nc][e] : -INFINITY;
                s[nc][2 + e] = pos < hib ? s[nc][2 + e] : -INFINITY;
                mx[0] = fmaxf(mx[0], s[nc][e]);
                mx[1] = fmaxf(mx[1], s[nc][2 + e]);
            }
        float al[2];
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            mx[hr] = quad_max(mx[hr]);
            const float mn = fmaxf(rm[hr], mx[hr]);
#pragma unroll
            for (int nc = 0; nc < NC; ++nc)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float& x = s[nc][2 * hr + e];
                    x = x == -INFINITY ? 0.0f : exp2f(x - mn);
                }
            float w[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float u0 = s[0][2 * hr + e] + s[2][2 * hr + e], u1 = s[1][2 * hr + e] + s[3][2 * hr + e];
                w[e] = u0 + u1;
                w[e] += __shfl_xor_sync(0xffffffffu, w[e], 2);
                w[e] += __shfl_xor_sync(0xffffffffu, w[e], 1);
            }
            al[hr] = exp2f(rm[hr] - mn);
            rl[hr] = fmaf(rl[hr], al[hr], w[0] + w[1]);
            rm[hr] = mn;
        }
        // O = O alpha + P V
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            acc[n][0] *= al[0];
            acc[n][1] *= al[0];
            acc[n][2] *= al[1];
            acc[n][3] *= al[1];
        }
#pragma unroll
        for (int kk = 0; kk < CHUNK / 16; ++kk) {
            const unsigned a0 = pack_h2(s[2 * kk][0], s[2 * kk][1]), a1 = pack_h2(s[2 * kk][2], s[2 * kk][3]);
            const unsigned a2 = pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), a3 = pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                unsigned b0, b1;
                ldsm_x2_t(b0, b1, &sm.v[buf][kk * 16 + (lane & 15)][n * 8]);
                mma16816(acc[n], a0, a1, a2, a3, b0, b1);
            }
        }
        if (!more || nb != b) {   // the split is complete: into the row's totals
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const FoldScale f = fold_split(tm[hr], rm[hr]);
                tl[hr] = fmaf(rl[hr], f.split, tl[hr] * f.total);
#pragma unroll
                for (int n = 0; n < NT; ++n)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        tot[n][2 * hr + e] = fmaf(acc[n][2 * hr + e], f.split, tot[n][2 * hr + e] * f.total);
                        acc[n][2 * hr + e] = 0.0f;
                    }
                rm[hr] = kNeg;
                rl[hr] = 0.0f;
            }
        }
        if (!more) break;
        arrived();
        __syncthreads();   // every warp is done with this chunk, every thread's copies of the next are in
        b = nb;
        chunk = nchunk;
        buf ^= 1;
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int m = hr ? mb : ma;
        if (m >= M) continue;
        float* o = out + ((int64_t) (m / G) * n_head + kvh * G + m % G) * WD + 2 * c;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            o[8 * n] = tot[n][2 * hr] / tl[hr];
            o[8 * n + 1] = tot[n][2 * hr + 1] / tl[hr];
        }
    }
}

}  // namespace
}  // namespace basalt::kernels
