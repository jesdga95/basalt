// src/models/mistral5/kernels/gdp_conv_segs.cuh - batched DeltaProduct convolution prep over segments (ops.cu).
// Included inside namespace basalt::models::mistral5 after conv_taps, conv_prep_row, warp_sum, softplusf, kGdpK, kMaxTaps, check.
#pragma once

#include <cstdint>

namespace {

__device__ __forceinline__ int find_gdp_seg(const GdpSeg* __restrict__ segs, int nseg, int rg) {
    int lo = 0, hi = nseg - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (rg >= segs[mid].row0) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// A batch window's rows, each segment's on its own session's state and records (layer offsets `off`).
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_segs_kernel(const float* __restrict__ proj, int64_t ld,
                                                                   const float* __restrict__ w, int cols, int taps,
                                                                   const float* __restrict__ ab_in, int64_t ld_ab,
                                                                   const float* __restrict__ a_log,
                                                                   const float* __restrict__ dt_bias, int heads, int n,
                                                                   float decay_lb, const GdpSeg* __restrict__ segs, int nseg, GdpOff off,
                                                                   const uint8_t* __restrict__ seg_of) {
    float wt[kMaxTaps];
    conv_taps(w, cols, taps, blockIdx.x, wt);
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    const int rg = blockIdx.y;
    const int k = seg_of ? (int) seg_of[rg] : find_gdp_seg(segs, nseg, rg);
    const GdpSeg sg = segs[k];
    float* hist = sg.conv_state + off.conv_state;
    conv_prep_row(proj + (size_t) sg.row0 * ld, ld, wt, hist, cols, taps, sg.rec_conv + off.rec,
                  sg.rows == 1 ? nullptr : sg.rec_in + off.rec, ab_in + (size_t) sg.row0 * ld_ab, sg.rec_ab + off.ab, ld_ab, a_log, dt_bias, heads, n,
                  decay_lb, rg - sg.row0, blockIdx.x, v, sg.rows == 1 ? hist : nullptr);
}

// Vectorized 4-tap path: 4 warps per block (each warp handles one 128-column vector via float4 loads/stores).
// Keeps conv_prep_row's exact tap accumulation order and lane-wise L2 norm reduction order.
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_segs_v4_kernel(const float* __restrict__ proj, int64_t ld,
                                                                      const float* __restrict__ w, int cols,
                                                                      const float* __restrict__ ab_in, int64_t ld_ab,
                                                                      const float* __restrict__ a_log,
                                                                      const float* __restrict__ dt_bias, int heads, int n,
                                                                      float decay_lb, const GdpSeg* __restrict__ segs, int nseg, GdpOff off,
                                                                      const uint8_t* __restrict__ seg_of) {
    const int nvec = cols / kGdpK;
    const int ab_block = (nvec + 3) / 4;
    if ((int) blockIdx.x == ab_block) {
        bk::pdl_wait();
        const int rg = blockIdx.y;
        const int k = seg_of ? (int) seg_of[rg] : find_gdp_seg(segs, nseg, rg);
        const GdpSeg sg = segs[k];
        const int r = rg - sg.row0;
        const float* abi = ab_in + (size_t) rg * ld_ab;
        float* abr = sg.rec_ab + off.ab + (size_t) r * ld_ab;
        for (int i = threadIdx.x; i < heads * (1 + n); i += kGdpK) {
            const float x = abi[i];
            abr[i] = i < heads ? expf(fmaxf(-expf(a_log[i]) * softplusf(x + dt_bias[i]), decay_lb)) : 1.0f / (1.0f + expf(-x));
        }
        return;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int vec = (int) blockIdx.x * 4 + warp;
    const int c0 = vec * kGdpK + lane * 4;
    float4 wt[4] = {};
    if (vec < nvec) {
        const float4* w4 = reinterpret_cast<const float4*>(w);
#pragma unroll
        for (int i = 0; i < 4; ++i) wt[i] = w4[c0 + i];
    }
    bk::pdl_wait();
    if (vec >= nvec) return;
    __shared__ float v[4][kGdpK];
    const int rg = blockIdx.y;
    const int k = seg_of ? (int) seg_of[rg] : find_gdp_seg(segs, nseg, rg);
    const GdpSeg sg = segs[k];
    const int r = rg - sg.row0;
    const int ld4 = (int) (ld >> 2), cols4 = cols >> 2, c4 = c0 >> 2;
    float* hist = sg.conv_state + off.conv_state;
    float* out = sg.rec_conv + off.rec;
    float* in = sg.rec_in + off.rec;
    const bool seg_ok =
        (((uintptr_t) hist | (uintptr_t) out | (sg.rows == 1 ? (uintptr_t) 0 : (uintptr_t) in)) & 15u) == 0u;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (seg_ok) {
        const float4* proj4 = reinterpret_cast<const float4*>(proj + (size_t) sg.row0 * ld);
        float4* hist4 = reinterpret_cast<float4*>(hist);
        float4 xs[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tt = r - 3 + j;
            xs[j] = tt >= 0 ? proj4[(size_t) tt * ld4 + c4] : hist4[(size_t) (3 + tt) * cols4 + c4];
        }
        if (sg.rows == 1) {
            hist4[(size_t) 0 * cols4 + c4] = xs[1];
            hist4[(size_t) 1 * cols4 + c4] = xs[2];
            hist4[(size_t) 2 * cols4 + c4] = xs[3];
        } else {
            float4* in4 = reinterpret_cast<float4*>(in);
            in4[(size_t) r * cols4 + c4] = xs[3];
        }
        acc[0] += wt[0].x * xs[0].x; acc[0] += wt[0].y * xs[1].x; acc[0] += wt[0].z * xs[2].x; acc[0] += wt[0].w * xs[3].x;
        acc[1] += wt[1].x * xs[0].y; acc[1] += wt[1].y * xs[1].y; acc[1] += wt[1].z * xs[2].y; acc[1] += wt[1].w * xs[3].y;
        acc[2] += wt[2].x * xs[0].z; acc[2] += wt[2].y * xs[1].z; acc[2] += wt[2].z * xs[2].z; acc[2] += wt[2].w * xs[3].z;
        acc[3] += wt[3].x * xs[0].w; acc[3] += wt[3].y * xs[1].w; acc[3] += wt[3].z * xs[2].w; acc[3] += wt[3].w * xs[3].w;
    } else {
        const float* pr = proj + (size_t) sg.row0 * ld;
        float xs[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tt = r - 3 + j;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                xs[j][i] = tt >= 0 ? pr[(size_t) tt * ld + c0 + i] : hist[(size_t) (3 + tt) * cols + c0 + i];
        }
        if (sg.rows == 1) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                hist[(size_t) 0 * cols + c0 + i] = xs[1][i];
                hist[(size_t) 1 * cols + c0 + i] = xs[2][i];
                hist[(size_t) 2 * cols + c0 + i] = xs[3][i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) in[(size_t) r * cols + c0 + i] = xs[3][i];
        }
        acc[0] += wt[0].x * xs[0][0]; acc[0] += wt[0].y * xs[1][0]; acc[0] += wt[0].z * xs[2][0]; acc[0] += wt[0].w * xs[3][0];
        acc[1] += wt[1].x * xs[0][1]; acc[1] += wt[1].y * xs[1][1]; acc[1] += wt[1].z * xs[2][1]; acc[1] += wt[1].w * xs[3][1];
        acc[2] += wt[2].x * xs[0][2]; acc[2] += wt[2].y * xs[1][2]; acc[2] += wt[2].z * xs[2][2]; acc[2] += wt[2].w * xs[3][2];
        acc[3] += wt[3].x * xs[0][3]; acc[3] += wt[3].y * xs[1][3]; acc[3] += wt[3].z * xs[2][3]; acc[3] += wt[3].w * xs[3][3];
    }
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = acc[i] / (1.0f + expf(-acc[i]));
    if (vec < heads * (1 + n)) {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[warp][lane * 4 + i] = y[i];
        __syncwarp();
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float val = v[warp][lane + 32 * i];
            ss += val * val;
        }
        ss = warp_sum(ss);
        const float inv = __shfl_sync(0xffffffffu, lane == 0 ? 1.0f / sqrtf(ss + 1e-6f) : 0.f, 0);
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = y[i] * inv;
    }
    if (seg_ok) {
        reinterpret_cast<float4*>(out)[(size_t) r * cols4 + c4] = make_float4(y[0], y[1], y[2], y[3]);
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) out[(size_t) r * cols + c0 + i] = y[i];
    }
}

}  // namespace

void gdp_conv_prep_segs(const float* proj, int64_t ld, const float* w, int rows, const GdpShape& s, const float* ab_in,
                        int64_t ld_ab, const float* a_log, const float* dt_bias, const GdpSeg* segs, int nseg, const GdpOff& off,
                        void* stream, const uint8_t* seg_of) {
    if (rows <= 0 || nseg <= 0) return;
    if (s.conv < 2 || s.conv > 9) basalt::throw_runtime("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    const int nvec = cols / kGdpK;
    const bool aligned = (s.conv == 4) && (cols % kGdpK == 0) && ((ld & 3) == 0) &&
                         ((off.conv_state & 3) == 0) && ((off.rec & 3) == 0) &&
                         ((((uintptr_t) proj | (uintptr_t) w) & 15) == 0);
    if (aligned) {
        bk::launch_pdl(gdp_conv_prep_segs_v4_kernel, dim3((unsigned) ((nvec + 3) / 4 + 1), (unsigned) rows), dim3(kGdpK), 0,
                       (cudaStream_t) stream, proj, ld, w, cols, ab_in, ld_ab, a_log, dt_bias, s.heads, s.n,
                       s.decay_lower_bound, segs, nseg, off, seg_of);
    } else {
        bk::launch_pdl(gdp_conv_prep_segs_kernel, dim3((unsigned) (nvec + 1), (unsigned) rows), dim3(kGdpK), 0,
                       (cudaStream_t) stream, proj, ld, w, cols, s.conv, ab_in, ld_ab, a_log, dt_bias, s.heads, s.n,
                       s.decay_lower_bound, segs, nseg, off, seg_of);
    }
    check("gdp_conv_prep_segs");
}
