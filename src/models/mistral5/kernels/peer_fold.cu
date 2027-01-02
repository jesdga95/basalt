// src/models/mistral5/kernels/peer_fold.cu - Fold helper rows into the convolution and one-row recurrent scan.
#include "basalt/throw.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"
#include "models/mistral5/kernels/q8_1_put.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace basalt::models::mistral5::asym {
namespace fold {
namespace bk = basalt::kernels;
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float softplusf(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}
constexpr int kMaxTaps = 9; // gdp_conv's taps at most

// The block's channel's taps (vector `vec`, thread t its column): weights, read before pdl_wait.
__device__ __forceinline__ void conv_taps(const float* __restrict__ w, int cols, int taps, int vec, float (&wt)[kMaxTaps]) {
    const int c = vec * kGdpK + threadIdx.x;
#pragma unroll
    for (int j = 0; j < kMaxTaps; ++j)
        wt[j] = j < taps && c < cols ? w[(size_t)c * taps + j] : 0.f;
}

__device__ __forceinline__ void conv_prep_row(const float* __restrict__ proj, int64_t ld, const float (&wt)[kMaxTaps],
                                              const float* __restrict__ state, int cols, int taps, float* __restrict__ out,
                                              float* __restrict__ in_copy, const float* ab_in, float* ab, int64_t ld_ab,
                                              const float* __restrict__ a_log, const float* __restrict__ dt_bias, int heads, int n,
                                              int r, int vec, float* v) {
    const int t = threadIdx.x;
    const int nvec = cols / kGdpK;
    if (vec == nvec) { // the decay and the betas
        const float* abi = ab_in + (size_t)r * ld_ab;
        float* abr = ab + (size_t)r * ld_ab;
        for (int i = t; i < heads * (1 + n); i += kGdpK) {
            const float x = abi[i];
            abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float acc = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int tt = r - (taps - 1) + j;
        const float x = tt >= 0 ? proj[(size_t)tt * ld + c] : state[(size_t)(taps - 1 + tt) * cols + c];
        acc += wt[j] * x;
        if (in_copy && j == taps - 1) in_copy[(size_t)r * cols + c] = x;
    }
    float y = acc / (1.0f + expf(-acc));
    if (vec < heads * (1 + n)) { // q of each head, then k of each (head, step): L2-normed
        v[t] = y;
        __syncthreads();
        if (t < 32) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ss += v[t + 32 * i] * v[t + 32 * i];
            ss = warp_sum(ss);
            if (t == 0) v[0] = 1.0f / sqrtf(ss + 1e-6f); // after every lane has read v
        }
        __syncthreads();
        y = y * v[0];
    }
    out[(size_t)r * cols + c] = y;
}

// Remote activations are a compact suffix of V and the entire gate.
// Load every remote value once. A suffix CTA rolls its four taps over all rows.
__global__ void __launch_bounds__(128) prep(float* proj, const float* remote, int n, const float* w, const float* state, int rows,
                                            float* out, float* in, float* ab, const float* a_log, const float* bias) {
    constexpr int cols = 16896, ld = 18432;
    const int vec = blockIdx.x, r = blockIdx.y, c = vec * 128 + threadIdx.x;
    const int cut = ld - n;
    float wt[kMaxTaps];
    conv_taps(w, cols, 4, vec, wt);
    bk::pdl_wait();
    if (vec > 132) {
        const int gate = c - 128;
        proj[r * ld + gate] = remote[r * n + gate - cut];
        return;
    }
    if (vec < 132 && c >= cut) {
        if (r) return;
        // The helper finished all its rows before the wait in product().
        // Issue the independent mapped reads together, then preserve the
        // scalar recurrence and its original accumulation order.
        const float* p = remote + (c - cut);
        float lane[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) lane[j] = j < rows ? __ldcv(p + j * n) : 0.f;
        asm volatile("" : "+f"(lane[0]), "+f"(lane[1]), "+f"(lane[2]), "+f"(lane[3]) :: "memory");
        float a = state[c], b = state[cols + c], d = state[2 * cols + c];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j >= rows) break;
            float e = lane[j];
            float acc = 0.f;
            acc += wt[0] * a;
            acc += wt[1] * b;
            acc += wt[2] * d;
            acc += wt[3] * e;
            in[j * cols + c] = e;
            out[j * cols + c] = acc / (1.f + expf(-acc));
            a = b;
            b = d;
            d = e;
        }
        return;
    }
    __shared__ float v[128];
    conv_prep_row(proj, ld, wt, state, cols, 4, out, in, ab, ab, 96, a_log, bias, 24, 3, r, vec, v);
}
} // namespace fold
void fold_prep(float* proj, const float* remote, int n, const float* w, const float* state, int rows, float* out, float* in, float* ab,
               const float* a_log, const float* bias, cudaStream_t st) {
    if (rows < 1 || rows > 4) basalt::throw_runtime("peer projection prep width");
    basalt::kernels::launch_pdl(fold::prep, dim3(145, rows), dim3(128), 0, st, proj, remote, n, w, state, rows, out, in, ab, a_log,
                                bias);
    if (cudaPeekAtLastError() != cudaSuccess) basalt::throw_runtime("peer projection kernel");
}
} // namespace basalt::models::mistral5::asym

namespace basalt::models::mistral5::asym {
namespace fold {
struct GridArgs {
    float* proj;
    const float* remote;
    int n;
    const float *w, *history;
    int rows;
    float *conv, *in, *ab;
    const float *alog, *bias, *state;
    float *next, *go;
    const float* norm;
    float eps;
    void* codes;
    const uint8_t* output;
    float* upd;
};
// Decode on the asymmetric layout. Each block owns a complete recurrent head.
// The tape for prefix replay is still written. Only consumers within the head
// bypass the global copy. No inter-block arrival counter or cross-head barrier.
__global__ void __launch_bounds__(1024, 1) single_head(GridArgs a) {
    constexpr int C = 16896, L = 18432, H = 24, W = 128;
    const int h = blockIdx.x, t = threadIdx.x, v = t / 32, x = t % 32, cut = L - a.n;
    __shared__ float f[4][704], z[4][64], coeff[4][4], gate[4][64], scale[4][4];
    // Q, three K vectors and three V vectors occupy disjoint channel ranges.
    if (t < 704) {
        const int c = t < 128 ? h * 128 + t : (t < 512 ? 3072 + h * 384 + t - 128 : 12288 + h * 192 + t - 512);
        const float4 wt = reinterpret_cast<const float4*>(a.w)[c];
        float a0 = a.history[c], a1 = a.history[C + c], a2 = a.history[2 * C + c];
        for (int r = 0; r < a.rows; ++r) {
            float a3 = c < cut ? a.proj[r * L + c] : a.remote[r * a.n + c - cut];
            float b = 0.f;
            b += wt.x * a0;
            b += wt.y * a1;
            b += wt.z * a2;
            b += wt.w * a3;
            a.in[r * C + c] = a3;
            const float y = b / (1.f + expf(-b));
            f[r][t] = y;
            if (t >= 512) a.conv[r * C + c] = y;
            a0 = a1;
            a1 = a2;
            a2 = a3;
        }
    } else if (t < 960) {
        const int r = (t - 704) / 64;
        if (r < a.rows) gate[r][t % 64] = a.remote[r * a.n + C + h * 64 + t % 64 - cut];
    } else if (t < 976) {
        const int j = (t - 960) % 4, r = (t - 960) / 4;
        if (r < a.rows) {
            int off = r * 96 + (j ? H + 3 * h + j - 1 : h);
            float q = a.ab[off];
            float y = j ? 1.f / (1.f + expf(-q)) : expf(-expf(a.alog[h]) * softplusf(q + a.bias[h]));
            coeff[r][j] = y;
            a.ab[off] = y;
        }
    }
    const int pos = h * 8192 + v * 128 + x;
    float s[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            s[j][i] = a.state[pos + j * 4096 + 32 * i];
    __syncthreads();
    if (v < 4 * a.rows) {
        const int r = v / 4, i = v % 4;
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float val = f[r][i * 128 + x + 32 * j];
            sum += val * val;
        }
        sum = warp_sum(sum);
        if (!x) scale[r][i] = 1.f / sqrtf(sum + 1.e-6f);
    }
    __syncthreads();
    if (t < 512) {
        const int c = t < W ? h * W + t : 3072 + h * 384 + t - W;
        for (int r = 0; r < a.rows; ++r) {
            const float a0 = f[r][t] * scale[r][t / W];
            f[r][t] = a0;
            a.conv[r * C + c] = a0;
        }
    }
    __syncthreads();
    for (int r = 0; r < a.rows; ++r) {
#pragma unroll
        for (int d = 0; d < 2; ++d)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                s[d][i] *= coeff[r][0];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            float k[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                k[i] = f[r][128 + j * 128 + x + i * 32];
#pragma unroll
            for (int d = 0; d < 2; ++d) {
                float dot = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    dot += s[d][i] * k[i];
                float delta = coeff[r][j + 1] * (f[r][512 + j * 64 + v + d * 32] - warp_sum(dot));
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    s[d][i] += delta * k[i];
            }
        }
#pragma unroll
        for (int d = 0; d < 2; ++d) {
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                dot += s[d][i] * f[r][x + i * 32];
            float result = warp_sum(dot) * (1.f / sqrtf(128.f));
            if (!x) z[r][v + d * 32] = result;
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            a.next[pos + j * 4096 + 32 * i] = s[j][i];
    __syncthreads();
    if (v < a.rows) {
        float sum = 0.f, b[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int c = x + j * 32;
            float g = gate[v][c];
            b[j] = z[v][c] * (g / (1.f + expf(-g)));
            sum += b[j] * b[j];
        }
        float inv = 1.f / sqrtf(warp_sum(sum) / 64.f + a.eps);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = h * 64 + x + j * 32;
            q8_1_put(b[j] * inv * a.norm[c], static_cast<Q81*>(a.codes), v * 1536 + c);
        }
    }
}
} // namespace fold
void grid_run(float* p, const float* remote, int n, const float* w, const float* hist, int rows, float* conv, float* in, float* ab,
              const float* alog, const float* bias, const float* st, float* next, float* go, const float* norm, float eps, void* codes,
              const uint8_t* output, float* upd, cudaStream_t stream) {
    fold::GridArgs a{p, remote, n, w, hist, rows, conv, in, ab, alog, bias, st, next, go, norm, eps, codes, output, upd};
    if (!output && n >= 1536 && n <= 4608 && rows >= 1 && rows <= 4) {
        fold::single_head<<<24, 1024, 0, stream>>>(a);
        if (auto e = cudaPeekAtLastError(); e != cudaSuccess) basalt::throw_runtime("%s", cudaGetErrorString(e));
        return;
    }
    basalt::throw_runtime("invalid single-head projection");
}
} // namespace basalt::models::mistral5::asym
