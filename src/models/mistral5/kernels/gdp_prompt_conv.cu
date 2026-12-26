// src/models/mistral5/kernels/gdp_prompt_conv.cu - in-place prompt DeltaProduct convolution, activation, L2 norm, and
// decay/beta preparation (basalt/models/mistral5/kernels.hpp).
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

void check_conv(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// Before the projection is overwritten, save each tile's incoming taps and advance the layer's state.
// Only tile zero reads or writes state. Every other tile reads the ends of the preceding projection rows.
__global__ void gdp_history_kernel(const float* __restrict__ proj, int64_t ld, float* __restrict__ state,
                                   float* __restrict__ history, int cols, int n, int rows) {
    bk::pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * cols) return;
    const int tile = blockIdx.y, r = (tile ? tile * GdpShape::kConvRows : rows) - n + i / cols;
    const float x = proj[(size_t) r * ld + i % cols];
    if (tile == 0) {
        history[i] = state[i];
        state[i] = x;
    } else {
        history[(size_t) tile * n * cols + i] = x;
    }
}

// Each block consumes a 128-column vector of one tile. Its taps slide in registers so an input
// can be overwritten as soon as the thread has loaded it. Norms use conv_prep_row's reduction order.
template <int TAPS>
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_rows_kernel(float* __restrict__ proj, int64_t ld,
                                                                   const float* __restrict__ w,
                                                                   const float* __restrict__ history, int cols,
                                                                   float* __restrict__ ab, int64_t ld_ab,
                                                                   const float* __restrict__ a_log,
                                                                   const float* __restrict__ dt_bias, int heads, int n,
                                                                   int rows) {
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    __shared__ float inv_s;
    const int t = threadIdx.x, vec = blockIdx.x, nvec = cols / kGdpK;
    const int r0 = blockIdx.y * GdpShape::kConvRows, r1 = min(r0 + GdpShape::kConvRows, rows);
    if (vec == nvec) {   // the decays and the betas
        for (int r = r0; r < r1; ++r) {
            float* abr = ab + (size_t) r * ld_ab;
            for (int i = t; i < heads * (1 + n); i += kGdpK) {
                const float x = abr[i];
                abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
            }
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float wt[TAPS], xs[TAPS];
#pragma unroll
    for (int j = 0; j < TAPS; ++j) wt[j] = w[(size_t) c * TAPS + j];
#pragma unroll
    for (int j = 0; j < TAPS - 1; ++j)
        xs[j] = history[((size_t) blockIdx.y * (TAPS - 1) + j) * cols + c];
    const bool norm = vec < heads * (1 + n);   // q of each head, then k of each (head, step): L2-normed
    for (int r = r0; r < r1; ++r) {
        xs[TAPS - 1] = proj[(size_t) r * ld + c];
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < TAPS; ++j) acc += wt[j] * xs[j];
#pragma unroll
        for (int j = 0; j < TAPS - 1; ++j) xs[j] = xs[j + 1];
        float y = acc / (1.0f + expf(-acc));
        if (norm) {
            v[t] = y;
            __syncthreads();
            if (t < 32) {
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
                ss = warp_sum(ss);
                if (t == 0) inv_s = 1.0f / sqrtf(ss + 1e-6f);
            }
            __syncthreads();
            y = y * inv_s;
        }
        proj[(size_t) r * ld + c] = y;
    }
}

// TAPS=4 warp-per-vector specialization: 4 warps/CTA = 4 independent 128-column vectors, each lane owning 4 strided
// channels (lane + 32*i, i=0..3) with float4 tap loads, zero __syncthreads() and zero SMEM. Sum order matches
// gdp_conv_prep_rows_kernel<4> bit for bit.
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_rows4_kernel(float* __restrict__ proj, int64_t ld,
                                                                    const float* __restrict__ w,
                                                                    const float* __restrict__ history, int cols,
                                                                    float* __restrict__ ab, int64_t ld_ab,
                                                                    const float* __restrict__ a_log,
                                                                    const float* __restrict__ dt_bias, int heads, int n,
                                                                    int rows) {
    bk::pdl_wait();
    const int tid = threadIdx.x;
    const int nvec = cols / kGdpK;
    const int vec_blocks = (nvec + 3) >> 2;
    const int r0 = blockIdx.y * GdpShape::kConvRows, r1 = min(r0 + GdpShape::kConvRows, rows);
    if ((int) blockIdx.x == vec_blocks) {   // the decays and the betas
        for (int r = r0; r < r1; ++r) {
            float* abr = ab + (size_t) r * ld_ab;
            for (int i = tid; i < heads * (1 + n); i += kGdpK) {
                const float x = abr[i];
                abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
            }
        }
        return;
    }
    const int wl = tid >> 5, lane = tid & 31;
    const int vec = (int) blockIdx.x * 4 + wl;
    if (vec >= nvec) return;
    const int c0 = vec * kGdpK + lane;
    float4 wt[4];
    float xs[4][3];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = c0 + 32 * i;
        wt[i] = *reinterpret_cast<const float4*>(w + (size_t) c * 4);
#pragma unroll
        for (int j = 0; j < 3; ++j)
            xs[i][j] = history[((size_t) blockIdx.y * 3 + j) * cols + c];
    }
    const bool norm = vec < heads * (1 + n);
    for (int r = r0; r < r1; ++r) {
        float* pr = proj + (size_t) r * ld;
        float y[4];
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float cur = pr[c0 + 32 * i];
            float acc = 0.f;
            acc += wt[i].x * xs[i][0];
            acc += wt[i].y * xs[i][1];
            acc += wt[i].z * xs[i][2];
            acc += wt[i].w * cur;
            xs[i][0] = xs[i][1];
            xs[i][1] = xs[i][2];
            xs[i][2] = cur;
            const float yi = acc / (1.0f + expf(-acc));
            y[i] = yi;
            if (norm) ss += yi * yi;
        }
        if (norm) {
            ss = warp_sum(ss);
            const float inv_s = __shfl_sync(0xffffffffu, 1.0f / sqrtf(ss + 1e-6f), 0);
#pragma unroll
            for (int i = 0; i < 4; ++i) y[i] *= inv_s;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) pr[c0 + 32 * i] = y[i];
    }
}

}  // namespace

void gdp_conv_prompt(float* proj, int64_t ld, const float* w, float* state, int rows, const GdpShape& s,
                     float* history, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, void* stream) {
    const int cols = s.conv_cols(), n = s.conv - 1;
    if (n < 1 || n > 8 || rows < n || ld < cols) throw std::runtime_error("mistral5 gdp_conv_prompt: taps, rows or stride");
    const auto st = (cudaStream_t) stream;
    const unsigned tiles = (unsigned) s.tiles(rows);
    bk::launch_pdl(gdp_history_kernel, dim3((unsigned) ((cols * n + 255) / 256), tiles), dim3(256), 0, st,
                   proj, ld, state, history, cols, n, rows);
    const dim3 grid((unsigned) (cols / kGdpK + 1), tiles);
    const auto go = [&](auto kernel) {
        bk::launch_pdl(kernel, grid, dim3(kGdpK), 0, st, proj, ld, w, history, cols, ab, ld_ab, a_log, dt_bias, s.heads, s.n, rows);
    };
    switch (s.conv) {
    case 2: go(gdp_conv_prep_rows_kernel<2>); break;
    case 3: go(gdp_conv_prep_rows_kernel<3>); break;
    case 4:
        if ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) {
            const dim3 grid4((unsigned) (((cols / kGdpK) + 3) / 4 + 1), tiles);
            bk::launch_pdl(gdp_conv_prep_rows4_kernel, grid4, dim3(kGdpK), 0, st, proj, ld, w, history, cols, ab, ld_ab,
                           a_log, dt_bias, s.heads, s.n, rows);
        } else {
            go(gdp_conv_prep_rows_kernel<4>);
        }
        break;
    case 5: go(gdp_conv_prep_rows_kernel<5>); break;
    case 6: go(gdp_conv_prep_rows_kernel<6>); break;
    case 7: go(gdp_conv_prep_rows_kernel<7>); break;
    case 8: go(gdp_conv_prep_rows_kernel<8>); break;
    default: go(gdp_conv_prep_rows_kernel<9>); break;
    }
    check_conv("gdp_conv_prompt");
}

}  // namespace basalt::models::mistral5
