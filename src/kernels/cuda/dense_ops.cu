// src/kernels/cuda/dense_ops.cu - see include/basalt/kernels/dense_ops.hpp.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_cells.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#define GGML_COMMON_DECL_CUDA
#include "basalt/ggml/ggml_common.h"
#include "philox.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <type_traits>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int HD = 256;   // attention head width

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

unsigned blocks_for(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets the total
__device__ __forceinline__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += red[i];
    return t;
}

__global__ void rms_norm_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                                     int64_t cols, int64_t ld_out, float eps) {
    __shared__ float red[32];
    const float* xr = x + (int64_t) blockIdx.x * cols;
    float* yr = out + (int64_t) blockIdx.x * ld_out;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss = fmaf(xr[c], xr[c], ss);
    const float inv = rsqrtf(block_sum(ss, red) / (float) cols + eps);
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = xr[c] * inv * w[c];
}

// (the elementwise kernels below go through launch_pdl: they read earlier kernels' outputs after pdl_wait, so those
// pointers are not __restrict__)
__global__ void add_scaled_kernel(float* x, const float* y, const float* __restrict__ scale, int64_t n) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += scale ? y[i] * *scale : y[i];
}

__global__ void rms_norm_rows_bf16_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
                                          float* __restrict__ out, int64_t cols, float eps) {
    __shared__ float red[32];
    const __nv_bfloat16* xr = x + (int64_t) blockIdx.x * cols;
    float* yr = out + (int64_t) blockIdx.x * cols;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) cols + eps);
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = __bfloat162float(xr[c]) * inv * w[c];
}
__global__ void add_scaled_bf16_kernel(__nv_bfloat16* x, const float* y, const float* __restrict__ scale, int64_t n) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + (scale ? y[i] * *scale : y[i]));
}
__global__ void to_bf16_kernel(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16_rn(x[i]);
}
__global__ void to_f32_kernel(const __nv_bfloat16* __restrict__ x, float* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(x[i]);
}

__global__ void scale_values_kernel(float* __restrict__ y, const float* __restrict__ scale, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= *scale;
}

__global__ void swiglu_scaled_kernel(const float* g, const float* u, const float* __restrict__ sg,
                                     const float* __restrict__ su, float* h, int64_t rows, int64_t width, int64_t ld) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int64_t r = i / width, c = i % width;
    const float gv = g[r * ld + c] * (sg ? *sg : 1.0f), uv = u[r * ld + c] * (su ? *su : 1.0f);
    h[i] = gv / (1.0f + expf(-gv)) * uv;
}

// swiglu_scaled_kernel without scales, its rows as bf16 (bitwise swiglu_scaled then window_gemm's pack)
__global__ void swiglu_bf16_kernel(const float* g, const float* u, uint16_t* h, int64_t rows, int64_t width, int64_t ld) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int64_t r = i / width, c = i % width;
    const float gv = g[r * ld + c] * 1.0f, uv = u[r * ld + c] * 1.0f;
    h[i] = __bfloat16_as_ushort(__float2bfloat16_rn(gv / (1.0f + expf(-gv)) * uv));
}

__global__ void swiglu_clamped_kernel(const float* g, const float* u, float limit, float* h, int64_t rows,
                                      int64_t width, int64_t ld) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int64_t r = i / width, c = i % width;
    const float gv = fminf(g[r * ld + c], limit), uv = fminf(fmaxf(u[r * ld + c], -limit), limit);
    h[i] = gv / (1.0f + expf(-gv)) * uv;
}

// y[t][n] = sum_k x[t][k] w[n][k], x fp32, w BF16, on tf32 tensor cores (mma m16n8k8): a warp per 16 rows x 48 outputs.
// x is split into two tf32 terms (hi + lo: about fp32's precision; BF16 weights are exact in tf32), fp32 accumulation.  In each 8-value step thread c's k-slots c and
// c + 4 take values 2c and 2c + 1, so its loads are contiguous pairs (the sum is the same dot product).
constexpr int RD_T = 16, RD_N = 48;
__device__ __forceinline__ unsigned tf32_of(float f) {
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(f));
    return r;
}
__global__ void __launch_bounds__(32) bf16_rows_dot_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                           float* __restrict__ y, int64_t T, int64_t N, int64_t K) {
    const int lane = threadIdx.x, g = lane >> 2, c = lane & 3;
    const int64_t t0 = (int64_t) blockIdx.x * RD_T, n0 = (int64_t) blockIdx.y * RD_N;
    const int64_t ta = min(t0 + g, T - 1), tb = min(t0 + g + 8, T - 1);
    const float* xa = x + ta * K + 2 * c;
    const float* xb = x + tb * K + 2 * c;
    const uint16_t* wr[RD_N / 8];
#pragma unroll
    for (int j = 0; j < RD_N / 8; ++j) wr[j] = w + min(n0 + 8 * j + g, N - 1) * K + 2 * c;
    float acc[RD_N / 8][4] = {};
    for (int64_t k = 0; k < K; k += 8) {
        const float2 fa = *reinterpret_cast<const float2*>(xa + k), fb = *reinterpret_cast<const float2*>(xb + k);
        const unsigned a0 = tf32_of(fa.x), a1 = tf32_of(fb.x), a2 = tf32_of(fa.y), a3 = tf32_of(fb.y);
        const unsigned l0 = tf32_of(fa.x - __uint_as_float(a0)), l1 = tf32_of(fb.x - __uint_as_float(a1));
        const unsigned l2 = tf32_of(fa.y - __uint_as_float(a2)), l3 = tf32_of(fb.y - __uint_as_float(a3));
#pragma unroll
        for (int j = 0; j < RD_N / 8; ++j) {
            const unsigned wv = *reinterpret_cast<const unsigned*>(wr[j] + k);
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                         : "r"(l0), "r"(l1), "r"(l2), "r"(l3), "r"(wv << 16), "r"(wv & 0xFFFF0000u));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(wv << 16), "r"(wv & 0xFFFF0000u));
        }
    }
#pragma unroll
    for (int j = 0; j < RD_N / 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int64_t t = t0 + g + (i >> 1) * 8, n = n0 + 8 * j + 2 * c + (i & 1);
            if (t < T && n < N) y[t * N + n] = acc[j][i];
        }
}

// bf16_rows_dot for few outputs over a long K (a loop controller's down product: 64 outputs, K 4608), where the kernel above
// gives too few warps: a block of RT_W warps takes 16 rows, each warp one 8-output tile; the rows' x and the warps' weight
// rows go through shared memory in double-buffered RT_KC-value stages (cp.async), so each step reads shared memory only.
// Each output runs the kernel above's chain (the same tf32 terms and mma steps in k order), so the results are the same bits.
constexpr int RT_W = 4, RT_KC = 128, RT_XS = RT_KC + 8, RT_WS = RT_KC + 8;
__device__ __forceinline__ void rt_cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src));
}
__global__ void __launch_bounds__(32 * RT_W) bf16_rows_dot_tiles_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                                        float* __restrict__ y, int64_t T, int64_t N, int64_t K) {
    __shared__ __align__(16) float xs[2][RD_T][RT_XS];
    __shared__ __align__(16) uint16_t ws[2][RT_W * 8][RT_WS];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int64_t t0 = (int64_t) blockIdx.x * RD_T, nb = (int64_t) blockIdx.y * RT_W * 8, n0 = nb + wid * 8;
    const bool live = n0 < N;
    const int nkc = (int) (K / RT_KC);
    // one stage: x rows [16][RT_KC] (512 16-byte pieces) and weight rows [RT_W * 8][RT_KC] (RT_W * 128 pieces)
    const auto load = [&](int buf, int kc) {
        const int64_t k0 = (int64_t) kc * RT_KC;
        for (int q = threadIdx.x; q < RD_T * RT_KC / 4; q += 32 * RT_W) {
            const int r = q / (RT_KC / 4), k4 = (q % (RT_KC / 4)) * 4;
            rt_cp16(&xs[buf][r][k4], x + min(t0 + r, T - 1) * K + k0 + k4);
        }
        for (int q = threadIdx.x; q < RT_W * 8 * RT_KC / 8; q += 32 * RT_W) {
            const int r = q / (RT_KC / 8), k8 = (q % (RT_KC / 8)) * 8;
            rt_cp16(&ws[buf][r][k8], w + min(nb + r, N - 1) * K + k0 + k8);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float acc[4] = {};
    load(0, 0);
    for (int kc = 0; kc < nkc; ++kc) {
        if (kc + 1 < nkc) {
            load((kc + 1) & 1, kc + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const int buf = kc & 1;
        if (live) {
            const float* xa = &xs[buf][g][2 * c];
            const float* xb = &xs[buf][g + 8][2 * c];
            const uint16_t* wr = &ws[buf][wid * 8 + g][2 * c];
#pragma unroll 8
            for (int k = 0; k < RT_KC; k += 8) {
                const float2 fa = *reinterpret_cast<const float2*>(xa + k), fb = *reinterpret_cast<const float2*>(xb + k);
                const unsigned wv = *reinterpret_cast<const unsigned*>(wr + k);
                const unsigned a0 = tf32_of(fa.x), a1 = tf32_of(fb.x), a2 = tf32_of(fa.y), a3 = tf32_of(fb.y);
                const unsigned l0 = tf32_of(fa.x - __uint_as_float(a0)), l1 = tf32_of(fb.x - __uint_as_float(a1));
                const unsigned l2 = tf32_of(fa.y - __uint_as_float(a2)), l3 = tf32_of(fb.y - __uint_as_float(a3));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                             : "r"(l0), "r"(l1), "r"(l2), "r"(l3), "r"(wv << 16), "r"(wv & 0xFFFF0000u));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(wv << 16), "r"(wv & 0xFFFF0000u));
            }
        }
        __syncthreads();
    }
    if (!live) return;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t t = t0 + g + (i >> 1) * 8, n = n0 + 2 * c + (i & 1);
        if (t < T && n < N) y[t * N + n] = acc[i];
    }
}

// y[t][n] = sum_k x[t][k] w[n][k] in fp32: a block of 128 threads per 32 rows x 64 outputs, K in steps of 16 through shared
// memory (both tiles k-major), each thread 4 rows x 4 outputs. Every output sums its products in k order, so a row's result
// does not depend on the rows beside it.
// Bitwise-identical 3-stage cp.async f32_rows_dot: loads row-major K=32 stages directly via 16B cp.async.cg (1 barrier/stage),
// reads strided rows (stride 36 floats == 4 banks mod 32 -> conflict-free LDS.128), and accumulates fmaf in exact k=0..K-1 order.
template <int BT, int BN, int BK, int ST, int THR_T, int THR_N, int MIN_BLK>
__global__ void __launch_bounds__(THR_T * THR_N, MIN_BLK)
f32_rows_dot_cpasync_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                            int64_t T, int64_t N, int64_t K) {
    constexpr int LD = BK + 4;
    constexpr int RT = BT / THR_T, RN = BN / THR_N;
    constexpr int NTHR = THR_T * THR_N;
    __shared__ __align__(16) float xs[ST][BT][LD];
    __shared__ __align__(16) float ws[ST][BN][LD];

    const int tid = threadIdx.x;
    const int tr = tid / THR_N, tc = tid % THR_N;
    const int64_t t0 = (int64_t) blockIdx.x * BT, n0 = (int64_t) blockIdx.y * BN;
    const int n_stages = (int) (K / BK);

    const auto issue_stage = [&](int s, int stg) {
        const int64_t k0 = (int64_t) stg * BK;
#pragma unroll
        for (int q = tid; q < BT * (BK / 4); q += NTHR) {
            const int r = q / (BK / 4), k4 = (q % (BK / 4)) * 4;
            rt_cp16(&xs[s][r][k4], x + min(t0 + r, T - 1) * K + k0 + k4);
        }
#pragma unroll
        for (int q = tid; q < BN * (BK / 4); q += NTHR) {
            const int r = q / (BK / 4), k4 = (q % (BK / 4)) * 4;
            rt_cp16(&ws[s][r][k4], w + min(n0 + r, N - 1) * K + k0 + k4);
        }
    };

    const int preload = min(ST - 1, n_stages);
    for (int stg = 0; stg < preload; ++stg) {
        issue_stage(stg, stg);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    float acc[RT][RN] = {};
    for (int stg = 0; stg < n_stages; ++stg) {
        const int cur = stg % ST;
        const int rem_after = min(ST - 2, (n_stages - 1) - stg);
        if (rem_after == 2) asm volatile("cp.async.wait_group 2;" ::: "memory");
        else if (rem_after == 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        if (stg + (ST - 1) < n_stages) {
            const int nxt = (stg + ST - 1) % ST;
            issue_stage(nxt, stg + ST - 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

#pragma unroll
        for (int k4 = 0; k4 < BK; k4 += 4) {
            float4 av[RT], bv[RN];
#pragma unroll
            for (int i = 0; i < RT; ++i) av[i] = *reinterpret_cast<const float4*>(&xs[cur][tr + i * THR_T][k4]);
#pragma unroll
            for (int j = 0; j < RN; ++j) bv[j] = *reinterpret_cast<const float4*>(&ws[cur][tc + j * THR_N][k4]);
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    acc[i][j] = fmaf(av[i].x, bv[j].x, acc[i][j]);
                    acc[i][j] = fmaf(av[i].y, bv[j].y, acc[i][j]);
                    acc[i][j] = fmaf(av[i].z, bv[j].z, acc[i][j]);
                    acc[i][j] = fmaf(av[i].w, bv[j].w, acc[i][j]);
                }
        }
    }

#pragma unroll
    for (int i = 0; i < RT; ++i) {
        const int64_t t = t0 + tr + i * THR_T;
        if (t < T) {
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                const int64_t n = n0 + tc + j * THR_N;
                if (n < N) y[t * N + n] = acc[i][j];
            }
        }
    }
}

constexpr int FD_T = 32, FD_N = 64, FD_K = 16;
__global__ void __launch_bounds__(128) f32_rows_dot_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                           float* __restrict__ y, int64_t T, int64_t N, int64_t K) {
    __shared__ __align__(16) float xs[FD_K][FD_T + 4];
    __shared__ __align__(16) float ws[FD_K][FD_N + 4];
    const int tid = threadIdx.x, tr = tid / (FD_N / 4), tc = tid % (FD_N / 4);
    const int64_t t0 = (int64_t) blockIdx.x * FD_T, n0 = (int64_t) blockIdx.y * FD_N;
    float acc[4][4] = {};
    for (int64_t k0 = 0; k0 < K; k0 += FD_K) {
        {
            const int r = tid / 4, kq = (tid % 4) * 4;
            const float4 v = *reinterpret_cast<const float4*>(x + min(t0 + r, T - 1) * K + k0 + kq);
            xs[kq][r] = v.x;
            xs[kq + 1][r] = v.y;
            xs[kq + 2][r] = v.z;
            xs[kq + 3][r] = v.w;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int n = r + h * FD_T;
                const float4 u = *reinterpret_cast<const float4*>(w + min(n0 + n, N - 1) * K + k0 + kq);
                ws[kq][n] = u.x;
                ws[kq + 1][n] = u.y;
                ws[kq + 2][n] = u.z;
                ws[kq + 3][n] = u.w;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < FD_K; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&xs[k][tr * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&ws[k][tc * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t t = t0 + tr * 4 + i, n = n0 + tc * 4 + j;
            if (t < T && n < N) y[t * N + n] = acc[i][j];
        }
}

// The GDN a/b projections of a prompt chunk with the gates fused: a and b are the first and last HV (= 48) rows of w
// [2 HV][K] (BF16), gate[t][h] = softplus(a + dt[h]) * ssm_a[h], beta[t][h] = sigmoid(b) - the expressions of gdn_gates.
// The product runs on BF16 tensor cores (m16n8k16): x is split into two BF16 terms (hi + lo, about 17 bits of x; the BF16
// weights are exact), fp32 accumulation.  A 2,048-row chunk is only 128 token tiles of 16, so K is split over a cluster
// of GP_S blocks (each a 64-token tile over all 96 rows and a K / GP_S slice); the partial sums meet through distributed
// shared memory, summed in rank order (deterministic), and each block applies the gates to its 8 tokens.  The four warps
// of a block read the same weights, so those come from L1.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES - its
// bf16_gdn_gating_proj_gemm_mma fuses the same gating into the a/b projection's epilogue over a split K.
constexpr int GP_AHEAD = 1;   // K / GP_S must be a multiple of 32 GP_AHEAD
constexpr int GP_S = 8, GP_TT = 64;
// In: FP32 x (two BF16 terms) or BF16 x (exact: one term); GP_HV the value heads (48 or 32)
template <class In, int GP_HV>
__global__ void __cluster_dims__(1, 1, GP_S) __launch_bounds__(128)
    gdn_gating_proj_kernel(const In* __restrict__ x, const uint16_t* __restrict__ w, const float* __restrict__ dt,
                           const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta, int64_t T,
                           int64_t K) {
    namespace cg = cooperative_groups;
    constexpr int GP_LD = 2 * GP_HV + 8, GP_NF = 2 * GP_HV / 8;
    __shared__ __align__(16) float part[GP_TT * GP_LD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int rank = blockIdx.z;
    const int64_t tile0 = (int64_t) blockIdx.x * GP_TT, t0 = tile0 + warp * 16;
    const int64_t kslice = K / GP_S, kbeg = rank * kslice;
    const int64_t ta = min(t0 + g, T - 1), tb = min(t0 + g + 8, T - 1);
    // thread c reads 8 consecutive k per 32 (an mma step takes them as the pairs 0,1 and 2,3: the k order inside a step is
    // free), so the four lanes of a row read 128 contiguous bytes of x and 64 of w, one wide load each
    const In* xa = x + ta * K + kbeg + 8 * c;
    const In* xb = x + tb * K + kbeg + 8 * c;
    const uint16_t* wp = w + (int64_t) g * K + kbeg + 8 * c;   // row 8 j + g of the 96
    float acc[GP_NF][4] = {};
    float4 qx[GP_AHEAD][4];   // the loads run GP_AHEAD steps of 32 k ahead of the products (a register queue)
    uint4 qw[GP_AHEAD][GP_NF];
    auto fetch = [&](int d, int64_t k) {
        if constexpr (sizeof(In) == 4) {
            qx[d][0] = *reinterpret_cast<const float4*>(xa + k);
            qx[d][1] = *reinterpret_cast<const float4*>(xa + k + 4);
            qx[d][2] = *reinterpret_cast<const float4*>(xb + k);
            qx[d][3] = *reinterpret_cast<const float4*>(xb + k + 4);
        } else {   // the eight BF16 values as raw bits in the first two queue slots
            const uint4 ua = *reinterpret_cast<const uint4*>(xa + k), ub = *reinterpret_cast<const uint4*>(xb + k);
            qx[d][0] = *reinterpret_cast<const float4*>(&ua);
            qx[d][2] = *reinterpret_cast<const float4*>(&ub);
        }
#pragma unroll
        for (int j = 0; j < GP_NF; ++j) qw[d][j] = *reinterpret_cast<const uint4*>(wp + (int64_t) 8 * j * K + k);
    };
    auto bf2 = [](float lo, float hi) { return __floats2bfloat162_rn(lo, hi); };
    auto bits = [](__nv_bfloat162 v) { return *reinterpret_cast<unsigned*>(&v); };
#pragma unroll
    for (int d = 0; d < GP_AHEAD; ++d) fetch(d, 32 * d);
    for (int64_t k = 0; k < kslice; k += 32 * GP_AHEAD) {
#pragma unroll
        for (int d = 0; d < GP_AHEAD; ++d) {
            float4 fx[4];
            uint4 wv[GP_NF];
#pragma unroll
            for (int i = 0; i < 4; ++i) fx[i] = qx[d][i];
#pragma unroll
            for (int j = 0; j < GP_NF; ++j) wv[j] = qw[d][j];
            if (k + 32 * (GP_AHEAD + d) < kslice) fetch(d, k + 32 * (GP_AHEAD + d));
#pragma unroll
            for (int step = 0; step < 2; ++step) {   // x = hi + lo, both BF16 (about 17 bits of x), one m16n8k16 each
                if constexpr (sizeof(In) == 2) {   // BF16 x: the codes themselves, one term
                    const uint4 ua = *reinterpret_cast<const uint4*>(&fx[0]), ub = *reinterpret_cast<const uint4*>(&fx[2]);
                    const unsigned h0 = step ? ua.z : ua.x, h1 = step ? ub.z : ub.x, h2 = step ? ua.w : ua.y, h3 = step ? ub.w : ub.y;
#pragma unroll
                    for (int j = 0; j < GP_NF; ++j) {
                        const unsigned b0 = step ? wv[j].z : wv[j].x, b1 = step ? wv[j].w : wv[j].y;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                     : "r"(h0), "r"(h1), "r"(h2), "r"(h3), "r"(b0), "r"(b1));
                    }
                    continue;
                }
                const float4 xa4 = fx[step], xb4 = fx[2 + step];
                const __nv_bfloat162 ha0 = bf2(xa4.x, xa4.y), ha1 = bf2(xa4.z, xa4.w);
                const __nv_bfloat162 hb0 = bf2(xb4.x, xb4.y), hb1 = bf2(xb4.z, xb4.w);
                const unsigned hi0 = bits(ha0), hi1 = bits(hb0), hi2 = bits(ha1), hi3 = bits(hb1);
                const unsigned lo0 = bits(bf2(xa4.x - __low2float(ha0), xa4.y - __high2float(ha0)));
                const unsigned lo1 = bits(bf2(xb4.x - __low2float(hb0), xb4.y - __high2float(hb0)));
                const unsigned lo2 = bits(bf2(xa4.z - __low2float(ha1), xa4.w - __high2float(ha1)));
                const unsigned lo3 = bits(bf2(xb4.z - __low2float(hb1), xb4.w - __high2float(hb1)));
#pragma unroll
                for (int j = 0; j < GP_NF; ++j) {
                    const unsigned b0 = step ? wv[j].z : wv[j].x, b1 = step ? wv[j].w : wv[j].y;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                 : "r"(lo0), "r"(lo1), "r"(lo2), "r"(lo3), "r"(b0), "r"(b1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                 : "r"(hi0), "r"(hi1), "r"(hi2), "r"(hi3), "r"(b0), "r"(b1));
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < GP_NF; ++j) {
        *reinterpret_cast<float2*>(part + (warp * 16 + g) * GP_LD + 8 * j + 2 * c) = make_float2(acc[j][0], acc[j][1]);
        *reinterpret_cast<float2*>(part + (warp * 16 + g + 8) * GP_LD + 8 * j + 2 * c) = make_float2(acc[j][2], acc[j][3]);
    }
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    const float* remote[GP_S];
#pragma unroll
    for (int q = 0; q < GP_S; ++q) remote[q] = cluster.map_shared_rank(part, q);
    for (int idx = tid; idx < (GP_TT / GP_S) * GP_HV; idx += 128) {
        const int tl = rank * (GP_TT / GP_S) + idx / GP_HV, h = idx % GP_HV;
        float a = 0.f, b = 0.f;
#pragma unroll
        for (int q = 0; q < GP_S; ++q) { a += remote[q][tl * GP_LD + h]; b += remote[q][tl * GP_LD + GP_HV + h]; }
        const int64_t t = tile0 + tl;
        if (t >= T) continue;
        const float v = a + dt[h];
        gate[t * GP_HV + h] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
        beta[t * GP_HV + h] = 1.0f / (1.0f + __expf(-b));
    }
    cluster.sync();   // no block leaves while another still reads its partial sums
}

// Block (row t, head j): j < n_head a query head, else a key/value head; one thread per head dim.
__device__ __forceinline__ float ldf(const float* p) { return *p; }
__device__ __forceinline__ float ldf(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ void stf(float* p, float v) { *p = v; }
__device__ __forceinline__ void stf(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
// no segment table: the call's rows are one window's
struct NoPrepSegs {};
// device-resident segment table: shared metadata plus this layer's KV pointers at stride `kv_stride`
struct DevPrepSegs {
    const AttnBatchMeta* meta = nullptr;
    const AttnSegKv* kv = nullptr;
    int kv_stride = 1;
};
template <int HDW, class In = float, class QO = float, class Segs = NoPrepSegs>
// (launched through launch_pdl: the earlier kernels' outputs are read after pdl_wait, so they are not __restrict__)
__global__ void __launch_bounds__(HDW) attn_qk_prepare_kernel(const In* q_full, const In* k, const In* v,
                                                            const float* __restrict__ q_norm,
                                                            const float* __restrict__ k_norm, float eps, RopeSpec rope,
                                                            const int32_t* pos, int n_head, int n_kv, QO* q_out,
                                                            __half* k_cache, __half* v_cache, int64_t cell0, int q_stride,
                                                            int64_t cap, const int32_t* cell0_dev, KvInt8 q8, KvFar far_kv,
                                                            Segs segs) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float red[HDW / 32];
    __shared__ float xs[HDW], ks8[HDW], vs8[HDW];
    int64_t t = blockIdx.x;
    // a batch window's row t: its inputs and outputs at row t, its cells those of its segment's session from the segment's
    // first position (the same arithmetic as the segment's own launch)
    int64_t seg_t = t;
    int64_t seg_cell0 = cell0;
    if constexpr (!std::is_same_v<Segs, NoPrepSegs>) {
        int sk = 0;
        if constexpr (std::is_same_v<Segs, DevPrepSegs>) {
            const AttnBatchMeta& m = *segs.meta;
            while (sk + 1 < m.n && t >= m.row0[sk + 1]) ++sk;
            seg_t = t - m.row0[sk];
            const AttnSegKv& kv = segs.kv[(size_t) sk * (size_t) segs.kv_stride];
            k_cache = (__half*) kv.kc;
            v_cache = (__half*) kv.vc;
            cell0_dev = m.pos0 + sk;
            q8 = kv.q8;
            far_kv = kv.far_kv;
        } else {
            while (sk + 1 < segs.n && t >= segs.row0[sk + 1]) ++sk;
            seg_t = t - segs.row0[sk];
            k_cache = (__half*) segs.kc[sk];
            v_cache = (__half*) segs.vc[sk];
            cell0_dev = segs.cell0[sk];
            seg_cell0 = segs.cell_host[sk];
            q8 = segs.q8[sk];
            far_kv = segs.far_kv[sk];
        }
    }
    const int j = blockIdx.y, d = threadIdx.x;
    const bool is_q = j < n_head;
    const int head = is_q ? j : j - n_head;
    const float x = is_q ? ldf(q_full + (t * n_head + head) * q_stride + d) : ldf(k + (t * n_kv + head) * HDW + d);
    // The learned q/k norm (the Qwen family's): unit RMS, then a per-dimension scale. A plain llama's checkpoint
    // carries neither tensor and its adapter passes null: q and k go to the rope exactly as the projections made
    // them (HF's LlamaAttention normalizes neither). Every block sees the same pointer, so the branch is uniform.
    float y;
    if (q_norm != nullptr) {
        const float inv = rsqrtf(block_sum(x * x, red) / (float) HDW + eps);
        y = x * inv * (is_q ? q_norm[d] : k_norm[d]);
    } else {
        y = x;
    }
    const int half = rope.rot / 2;
    xs[d] = y;
    __syncthreads();
    if (d < rope.rot) {
        const int i = d < half ? d : d - half;
        const float inv_freq = rope.inv_freq[i];
        const float ang = (float) pos[t * 3 + rope.axis[i]] * inv_freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        if (rope.mscale != 1.0f) {
            sn *= rope.mscale;
            cs *= rope.mscale;
        }
        y = d < half ? y * cs - xs[d + half] * sn : y * cs + xs[d - half] * sn;
    }
    // an NVFP4 cache holds the keys turned by the Hadamard transform, so the queries read against it are turned too (the
    // transform is orthonormal: every dot product is the same); K8V5 turns K, V and every query alike. The whole block
    // takes this branch or none of it.
    if constexpr (HDW == 256) {
        if (q8.fp4 || q8.k8v5) y = kv4_hadamard256(y, xs, d);
    }
    if (is_q) {
        stf(q_out + (t * n_head + head) * HDW + d, y);
        return;
    }
    const int64_t c0 = cell0_dev ? (int64_t) *cell0_dev : seg_cell0;
    int64_t cell = cap > 0 ? (c0 + seg_t) % cap : c0 + seg_t;
    const bool fa = cell >= far_kv.at;   // a split cache's far cell: its row in the far buffers
    if (fa) cell -= far_kv.at;
    const float vv = ldf(v + (t * n_kv + head) * HDW + d);
    if (!q8.k) {
        kv_head(fa ? (__half*) far_kv.k : k_cache, fa ? 0 : q8.cs, cell, n_kv, head, HDW)[d] = __float2half_rn(y);
        kv_head(fa ? (__half*) far_kv.v : v_cache, fa ? 0 : q8.cs, cell, n_kv, head, HDW)[d] = __float2half_rn(vv);
        return;
    }
    if (fa) q8 = far_kv.q8;
    if (q8.k8v5) {
        // K8V5: K's Q8_0 block and V's Q5_1 block of this 32-value group; the warp is the group (d / 32), the lane the
        // element. V was turned by the same transform as K and the query above, so the output is rotated back later.
        const float vr = kv4_hadamard256(vv, xs, d);
        const int b = d >> 5, lane = d & 31;
        uint16_t kd;
        const int8_t kq = kv8_q8_lane(y, kd);
        kv8_store_q8(kv_head(reinterpret_cast<block_q8_0_kv*>(q8.k), q8.cs, cell, n_kv, head,
                             (int64_t) (kv8_key_bytes(HDW) / sizeof(block_q8_0_kv))) + b, lane, kd, kq);
        uint16_t vd, vm;
        uint32_t qh;
        const uint8_t byte = kv8_q5_lane(vr, vd, vm, qh);
        kv8_store_q5(kv_head(reinterpret_cast<block_q5_1_kv*>(q8.v), q8.cs, cell, n_kv, head,
                             (int64_t) (kv8_value_bytes(HDW) / sizeof(block_q5_1_kv))) + b, lane, vd, vm, qh, byte);
        return;
    }
    if (q8.fp4) {
        // NVFP4: per 16 values (16 lanes of a warp) the E4M3 scale amax / 6, each value the nearest E2M1 code against the
        // decoded scale; a lane pair packs its two codes into one byte, the even dim in the low nibble
        const uint32_t sk = kv4_group_scale(kv4_amax16(y)), sv = kv4_group_scale(kv4_amax16(vv));
        const uint32_t ck = kv4_group_code(y, kv4_e4m3_value(sk)), cv = kv4_group_code(vv, kv4_e4m3_value(sv));
        const uint32_t nk = __shfl_down_sync(0xffffffffu, ck, 1), nv = __shfl_down_sync(0xffffffffu, cv, 1);
        if ((d & 1) == 0) {
            kv_head(reinterpret_cast<uint8_t*>(q8.k), q8.cs, cell, n_kv, head, HDW / 2)[d / 2] = (uint8_t) (ck | (nk << 4));
            kv_head(reinterpret_cast<uint8_t*>(q8.v), q8.cs, cell, n_kv, head, HDW / 2)[d / 2] = (uint8_t) (cv | (nv << 4));
        }
        if ((d & 15) == 0) {
            kv_head(reinterpret_cast<uint8_t*>(q8.ks), q8.cs, cell, n_kv, head, HDW / 16)[d / 16] = (uint8_t) sk;
            kv_head(reinterpret_cast<uint8_t*>(q8.vs), q8.cs, cell, n_kv, head, HDW / 16)[d / 16] = (uint8_t) sv;
        }
        return;
    }
    // int8: per 64 values, scale = amax / 127 (stored fp16), codes rounded to nearest against the stored scale; a group
    // is two warps: each warp's max by shuffles, then the pair's (a max is exact in any order)
    float ak = fabsf(y), av = fabsf(vv);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, o));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
    }
    if ((d & 31) == 0) {
        ks8[d >> 5] = ak;
        vs8[d >> 5] = av;
    }
    __syncthreads();
    const int w0 = (d >> 5) & ~1;
    ak = fmaxf(ks8[w0], ks8[w0 + 1]);
    av = fmaxf(vs8[w0], vs8[w0 + 1]);
    const __half hk = __float2half_rn(ak / 127.0f), hv = __float2half_rn(av / 127.0f);
    const float sk = __half2float(hk), sv = __half2float(hv);
    const float qk = sk > 0.0f ? rintf(y / sk) : 0.0f, qv = sv > 0.0f ? rintf(vv / sv) : 0.0f;
    kv_head(q8.k, q8.cs, cell, n_kv, head, HDW)[d] = (int8_t) fmaxf(-127.0f, fminf(127.0f, qk));
    kv_head(q8.v, q8.cs, cell, n_kv, head, HDW)[d] = (int8_t) fmaxf(-127.0f, fminf(127.0f, qv));
    if ((d & 63) == 0) {
        kv_head(q8.ks, q8.cs, cell, n_kv, head, HDW / 64)[d / 64] = __half_as_ushort(hk);
        kv_head(q8.vs, q8.cs, cell, n_kv, head, HDW / 64)[d / 64] = __half_as_ushort(hv);
    }
}

// Mode 0: out = the convolution; 1: out += it (bitwise add_scaled after mode 0); 2: its bf16 rows into out16
// (bitwise window_gemm's pack after mode 0)
template <int Mode>
__global__ void dyn_conv2_kernel(const float* x, const float* dyn, int64_t ld_dyn, const float* __restrict__ base, float* out,
                                 uint16_t* out16, int64_t T, int64_t H, int group, WindowSegs segs) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * H) return;
    const int64_t t = i / H, c = i % H;
    const int64_t groups = H / group;
    const float* dr = dyn + t * ld_dyn;
    float acc = (base[c] + dr[c / group]) * x[i];
    if (t > seg_first(segs, (int) t)) acc += (base[H + c] + dr[groups + c / group]) * x[i - H];
    if constexpr (Mode == 0) out[i] = acc;
    else if constexpr (Mode == 1) out[i] += acc;
    else out16[i] = __bfloat16_as_ushort(__float2bfloat16_rn(acc));
}

// candidate k's score at position p: its log probability plus the selector's dot v (0 without a predecessor)
__device__ __forceinline__ float candidate_score(const float* row, int k, float v, int p, const float* u_scale,
                                                 const float* c_scale) {
    const int32_t cand = __float_as_int(row[2 + 2 * k]);
    const float us = u_scale ? u_scale[p] : 1.0f;
    const float cs = c_scale ? c_scale[p] : 1.0f;
    return cand >= 0 ? us * row[3 + 2 * k] + cs * v : -INFINITY;
}

// token id's selector row: its shortlisted row, else the whole table's (SelectorRows)
__device__ __forceinline__ const uint16_t* selector_row(const uint16_t* rows, const uint16_t* all, const int32_t* col_of,
                                                        int32_t id, int rank) {
    if (col_of == nullptr) return rows + (size_t) id * rank;
    const int32_t c = __ldg(col_of + id);
    return c >= 0 ? rows + (size_t) c * rank : all + (size_t) id * rank;
}

// the selector's dot of candidate `cand` after `prev` at position p, on one warp: lane L adds its ranks L, L + 32, ..
// in order (ph = pred * h rounded, then one FMA), then the warp's xor tree
__device__ __forceinline__ float candidate_dot(const float* h, const uint16_t* pred, const uint16_t* succ, int rank,
                                               int32_t prev, int32_t cand, int p, int lane, const SelectorRows& sel) {
    const uint16_t* pr = selector_row(pred, sel.pred_all, sel.col_of, prev, rank);
    const uint16_t* sr = selector_row(succ, sel.succ_all, sel.col_of, cand, rank);
    float v = 0.0f;
    for (int i = lane; i < rank; i += 32) {
        const float ph = __fmul_rn(__uint_as_float((uint32_t) pr[i] << 16), h[(size_t) p * rank + i]);
        v = __fmaf_rn(ph, __uint_as_float((uint32_t) sr[i] << 16), v);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One thread's pick at position p from the scores: the best score (temperature <= 0), or a draw from
// softmax(score / temperature) on Philox's draft stream at (seed, pos0 + p).  q gets that softmax (one-hot at the best
// for an argmax pick), conf the best entry's share (*id and *conf: the position's outputs).  Returns the picked
// candidate's index, -1 when the row has none.
__device__ int candidate_pick(const float* row, const float* score, int top, int p, const CandidateDraw& draw,
                              int32_t* id, float* conf) {
    int best = -1;
    int first_valid = -1;
    float best_s = -INFINITY;
    for (int k = 0; k < top; ++k) {
        const int32_t ck = __float_as_int(row[2 + 2 * k]);
        if (ck < 0) continue;
        if (first_valid < 0) first_valid = k;
        if (!isnan(score[k]) && (best < 0 || score[k] > best_s)) { best = k; best_s = score[k]; }
    }
    if (draw.q_ids)
        for (int k = 0; k < top; ++k) draw.q_ids[(size_t) p * top + k] = __float_as_int(row[2 + 2 * k]);
    if (first_valid < 0) {
        if (draw.q_p)
            for (int k = 0; k < top; ++k) draw.q_p[(size_t) p * top + k] = 0.0f;
        *id = 0;
        *conf = 0.0f;
        return -1;
    }
    if (best < 0) best = first_valid;
    const bool finite_best = isfinite(best_s);
    float z = 0.0f;
    if (finite_best) {
        for (int k = 0; k < top; ++k)
            if (score[k] > -INFINITY) z += expf(score[k] - best_s);
    } else {
        z = 1.0f;
    }
    int pick = best;
    if (draw.temperature > 0.0f && finite_best) {
        const float inv_t = 1.0f / draw.temperature;
        float zt = 0.0f;
        for (int k = 0; k < top; ++k) {
            if (score[k] > -INFINITY)
                zt += (score[k] == best_s) ? 1.0f : expf((score[k] - best_s) * inv_t);
        }
        const float u = philox_uniform(draw.seed, (uint64_t) (draw.pos0 + p), kPhiloxDraft) * zt;
        float cum = 0.0f;
        bool found = false;
        for (int k = 0; k < top; ++k) {
            const float e = score[k] > -INFINITY
                                ? ((score[k] == best_s) ? 1.0f : expf((score[k] - best_s) * inv_t))
                                : 0.0f;
            if (draw.q_p) draw.q_p[(size_t) p * top + k] = e / zt;
            cum += e;
            if (!found && e > 0.0f && u < cum) { pick = k; found = true; }
        }
    } else if (draw.q_p) {
        for (int k = 0; k < top; ++k) draw.q_p[(size_t) p * top + k] = k == best ? 1.0f : 0.0f;
    }
    *id = __float_as_int(row[2 + 2 * pick]);
    *conf = z > 0.0f ? 1.0f / z : 0.0f;
    return pick;
}

// One block of `rank` threads walks the positions: each warp scores its candidates after the pick before (a warp sum
// over the rank), then one thread picks.  Two barriers a position.
__global__ void candidate_path_kernel(const float* __restrict__ lp_rows, int stride, int top, const float* __restrict__ h,
                                      const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ, int rank,
                                      const int32_t* __restrict__ anchor, int n, int32_t* __restrict__ ids,
                                      float* __restrict__ conf, CandidateDraw draw,
                                      const float* __restrict__ u_scale, const float* __restrict__ c_scale,
                                      int64_t lp_slot, int64_t h_slot, int64_t anchor_slot, int64_t out_slot,
                                      SelectorRows sel, const CandidateDraw* __restrict__ draws = nullptr) {
    __shared__ float score[64];
    __shared__ int32_t prev_s;
    const int r = threadIdx.x, lane = r & 31, warp = r >> 5, warps = blockDim.x >> 5;
    if (draws != nullptr) draw = draws[blockIdx.x];
    lp_rows += (size_t) blockIdx.x * lp_slot;   // a launch of several slots: this block's
    h += (size_t) blockIdx.x * h_slot;
    anchor += (size_t) blockIdx.x * anchor_slot;
    ids += (size_t) blockIdx.x * out_slot;
    conf += (size_t) blockIdx.x * out_slot;
    if (r == 0) prev_s = *anchor;
    __syncthreads();
    for (int p = 0; p < n; ++p) {
        const float* row = lp_rows + (size_t) p * stride;
        const int32_t prev = prev_s;
        for (int k = warp; k < top; k += warps) {
            const int32_t cand = __float_as_int(row[2 + 2 * k]);
            const float v = cand >= 0 && prev >= 0 ? candidate_dot(h, pred, succ, rank, prev, cand, p, lane, sel) : 0.0f;
            if (lane == 0) score[k] = candidate_score(row, k, v, p, u_scale, c_scale);
        }
        __syncthreads();
        if (r == 0) {
            const int pick = candidate_pick(row, score, top, p, draw, ids + p, conf + p);
            prev_s = pick >= 0 ? __float_as_int(row[2 + 2 * pick]) : -1;
        }
        __syncthreads();
    }
}

// The walk's selector dots for every predecessor it could take, all at once: block (k', p) takes the predecessor
// row p - 1's candidate k' (the anchor at p = 0), warp k candidate k of row p; pairs[p][k'][k] (unset where either
// is missing).  The walk then only reads them.
__global__ void candidate_pairs_kernel(const float* __restrict__ lp_rows, int stride, int top, const float* __restrict__ h,
                                       const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ, int rank,
                                       const int32_t* __restrict__ anchor, float* __restrict__ pairs, SelectorRows sel) {
    pdl_wait();
    const int kp = blockIdx.x, p = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    if (p == 0 && kp > 0) return;
    const int32_t prev = p == 0 ? *anchor : __float_as_int(lp_rows[(size_t) (p - 1) * stride + 2 + 2 * kp]);
    if (prev < 0) return;
    const float* row = lp_rows + (size_t) p * stride;
    float* out = pairs + ((size_t) p * top + kp) * top;
    for (int k = warp; k < top; k += warps) {
        const int32_t cand = __float_as_int(row[2 + 2 * k]);
        if (cand < 0) continue;
        const float v = candidate_dot(h, pred, succ, rank, prev, cand, p, lane, sel);
        if (lane == 0) out[k] = v;
    }
}

// candidate_path_kernel's walk over the pair scores, in chunks of positions: (1) every position's pick for every state
// the walk can reach it in (after candidate k' of the position before, or with no predecessor), each by its own thread;
// (2) one thread follows the picks from the chunk's first state; (3) the walked states' picks again, with their outputs.
// A pick is candidate_pick of the same scores as the serial walk's, so the same bits.
constexpr int kWalkThreads = 512, kWalkStates = 4096;
__device__ __forceinline__ int walk_pick(const float* __restrict__ lp_rows, int stride, int top, const float* __restrict__ pairs,
                                         int p, int state, const CandidateDraw& draw, const float* __restrict__ u_scale,
                                         const float* __restrict__ c_scale, int32_t* id, float* conf) {
    const float* row = lp_rows + (size_t) p * stride;
    const bool has_prev = state < top;   // state top: no predecessor
    const float* pr = pairs + ((size_t) p * top + (has_prev ? state : 0)) * top;
    float score[64];
    for (int k = 0; k < top; ++k) {
        const int32_t cand = __float_as_int(row[2 + 2 * k]);
        score[k] = candidate_score(row, k, cand >= 0 && has_prev ? pr[k] : 0.0f, p, u_scale, c_scale);
    }
    return candidate_pick(row, score, top, p, draw, id, conf);
}

__global__ void __launch_bounds__(kWalkThreads) candidate_walk_kernel(const float* __restrict__ lp_rows, int stride, int top,
                                                                     const int32_t* __restrict__ anchor, int n,
                                                                     const float* __restrict__ pairs, int32_t* __restrict__ ids,
                                                                     float* __restrict__ conf, CandidateDraw draw,
                                                                     const float* __restrict__ u_scale,
                                                                     const float* __restrict__ c_scale) {
    pdl_wait();
    __shared__ int8_t picks[kWalkStates];   // [position in the chunk][state]: the pick, -1 none
    __shared__ uint8_t walked[kWalkStates / 2];
    __shared__ int state0;
    const int tid = threadIdx.x, states = top + 1, chunk = kWalkStates / 2 / states;
    CandidateDraw quiet = draw;
    quiet.q_ids = nullptr;
    quiet.q_p = nullptr;
    if (tid == 0) state0 = *anchor >= 0 ? 0 : top;
    for (int p0 = 0; p0 < n; p0 += chunk) {
        const int np = min(chunk, n - p0);
        for (int i = tid; i < np * states; i += kWalkThreads) {
            int32_t id;
            float c;
            picks[i] = (int8_t) walk_pick(lp_rows, stride, top, pairs, p0 + i / states, i % states, quiet, u_scale, c_scale, &id, &c);
        }
        __syncthreads();
        if (tid == 0) {
            int st = state0;
            for (int j = 0; j < np; ++j) {
                walked[j] = (uint8_t) st;
                const int pick = picks[j * states + st];
                st = pick >= 0 ? pick : top;
            }
            state0 = st;
        }
        __syncthreads();
        for (int j = tid; j < np; j += kWalkThreads)
            (void) walk_pick(lp_rows, stride, top, pairs, p0 + j, walked[j], draw, u_scale, c_scale, ids + p0 + j, conf + p0 + j);
        __syncthreads();
    }
}

__global__ void attn_gate_kernel(const float* __restrict__ attn, const float* __restrict__ q_full, float* __restrict__ out,
                                 int64_t n, int n_head) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t th = i / HD, d = i % HD;
    const float g = q_full[th * 2 * HD + HD + d];
    out[i] = attn[i] / (1.0f + expf(-g));
}

// attn_gate_kernel's values of one token's row (block per token) for the out projection.  E4M3: rounded with scale
// amax / 448 as prefill::fp8::quantize rounds them (bitwise).  Else rounded to BF16 (out16) with the token's largest
// |value| as stored (rowmax, for prefill::fp4_dense::quantize_amax).
template <class Q, class A = float, bool E4M3 = true>
__global__ void __launch_bounds__(256) attn_gate_token_kernel(const A* __restrict__ attn, const Q* __restrict__ q_full,
                                                              int n_head, uint8_t* __restrict__ codes, float* __restrict__ scales,
                                                              __nv_bfloat16* __restrict__ out16 = nullptr,
                                                              float* __restrict__ rowmax = nullptr) {
    constexpr int kPer = 8;   // values a thread keeps: n_head * HD <= 256 * 4 * kPer
    __shared__ float red[8];
    const int64_t t = blockIdx.x;
    const int cols = n_head * HD;
    float4 v[kPer];
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int i = (j * 256 + (int) threadIdx.x) * 4;
        if (i >= cols) break;
        const int h = i / HD, d = i % HD;
        float4 a;
        if constexpr (sizeof(A) == 4) {
            a = *reinterpret_cast<const float4*>(attn + t * cols + i);
        } else {
            const uint2 u = *reinterpret_cast<const uint2*>(attn + t * cols + i);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            a = make_float4(x0.x, x0.y, x1.x, x1.y);
        }
        float4 g;
        if constexpr (sizeof(Q) == 4) {
            g = *reinterpret_cast<const float4*>(q_full + (t * n_head + h) * 2 * HD + HD + d);
        } else {
            const uint2 u = *reinterpret_cast<const uint2*>(q_full + (t * n_head + h) * 2 * HD + HD + d);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            g = make_float4(a.x, a.y, b.x, b.y);
        }
        const float4 val = make_float4(a.x / (1.0f + expf(-g.x)), a.y / (1.0f + expf(-g.y)),
                                       a.z / (1.0f + expf(-g.z)), a.w / (1.0f + expf(-g.w)));
        if constexpr (E4M3) {
            v[j] = val;
            m = fmaxf(m, fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w))));
        } else {
            const __nv_bfloat162 lo = __floats2bfloat162_rn(val.x, val.y);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(val.z, val.w);
            *reinterpret_cast<uint2*>(out16 + t * cols + i) =
                make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
            m = fmaxf(m, fmaxf(fmaxf(fabsf(__low2float(lo)), fabsf(__high2float(lo))),
                               fmaxf(fabsf(__low2float(hi)), fabsf(__high2float(hi)))));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, red[i]);
    if constexpr (E4M3) {
        if (threadIdx.x == 0) scales[t] = amax / 448.0f;
        const float q = amax > 0.0f ? 448.0f / amax : 0.0f;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int i = (j * 256 + (int) threadIdx.x) * 4;
            if (i >= cols) break;
            const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v[j].x * q, v[j].y * q), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v[j].z * q, v[j].w * q), __NV_SATFINITE, __NV_E4M3);
            *reinterpret_cast<uint32_t*>(codes + t * cols + i) = (uint32_t) lo | ((uint32_t) hi << 16);
        }
    } else {
        if (threadIdx.x == 0 && rowmax) rowmax[t] = amax;
    }
}


}  // namespace


void rms_norm_rows(const float* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream,
                   int64_t ld_out) {
    if (rows <= 0) return;
    rms_norm_rows_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(x, w, out, cols, ld_out > 0 ? ld_out : cols, eps);
    check("rms_norm_rows");
}

void add_scaled(float* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    launch_pdl(add_scaled_kernel, blocks_for(n), dim3(256), 0, (cudaStream_t) stream, x, y, scale, n);
    check("add_scaled");
}

void rms_norm_rows(const uint16_t* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0) return;
    rms_norm_rows_bf16_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), w, out,
                                                                                  cols, eps);
    check("rms_norm_rows");
}
void add_scaled(uint16_t* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    launch_pdl(add_scaled_bf16_kernel, blocks_for(n), dim3(256), 0, (cudaStream_t) stream, reinterpret_cast<__nv_bfloat16*>(x), y,
               scale, n);
    check("add_scaled");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_bf16_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(x, reinterpret_cast<__nv_bfloat16*>(y), n);
    check("to_bf16");
}
void to_f32(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f32_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), y, n);
    check("to_f32");
}

void scale_values(float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0 || scale == nullptr) return;
    scale_values_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(y, scale, n);
    check("scale_values");
}

void swiglu_scaled(const float* g, const float* u, const float* sg, const float* su, float* h, int64_t rows,
                   int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_scaled_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, sg, su, h, rows, width,
               ld_gu);
    check("swiglu_scaled");
}

void swiglu_bf16(const float* g, const float* u, void* h, int64_t rows, int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_bf16_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, (uint16_t*) h, rows,
               width, ld_gu);
    check("swiglu_bf16");
}

void swiglu_clamped(const float* g, const float* u, float limit, float* h, int64_t rows, int64_t width, int64_t ld_gu,
                    void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_clamped_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, limit, h, rows,
               width, ld_gu);
    check("swiglu_clamped");
}

void bf16_rows_dot(const float* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void* stream, bool tiles) {
    if (T <= 0) return;
    if (K % 8 != 0) { basalt::log::error("basalt", "bf16_rows_dot: K %lld", (long long) K); std::exit(1); }
    if (tiles && N <= 64 && K >= 1024 && K % RT_KC == 0) {   // few outputs over a long K: a warp per 8 outputs, x staged once
        bf16_rows_dot_tiles_kernel<<<dim3((unsigned) ((T + RD_T - 1) / RD_T), (unsigned) ((N + 8 * RT_W - 1) / (8 * RT_W))), 32 * RT_W, 0,
                                     (cudaStream_t) stream>>>(x, w, y, T, N, K);
        check("bf16_rows_dot");
        return;
    }
    bf16_rows_dot_kernel<<<dim3((unsigned) ((T + RD_T - 1) / RD_T), (unsigned) ((N + RD_N - 1) / RD_N)), 32, 0,
                           (cudaStream_t) stream>>>(x, w, y, T, N, K);
    check("bf16_rows_dot");
}

void f32_rows_dot(const float* x, const float* w, float* y, int64_t T, int64_t N, int64_t K, void* stream) {
    if (T <= 0) return;
    if (K % FD_K != 0) { basalt::log::error("basalt", "f32_rows_dot: K %lld", (long long) K); std::exit(1); }
    if (K % 32 == 0 && (((uintptr_t) x | (uintptr_t) w) & 15) == 0) {
        if (T < 1024) {
            f32_rows_dot_cpasync_kernel<16, 32, 32, 3, 8, 8, 6>
                <<<dim3((unsigned) ((T + 15) / 16), (unsigned) ((N + 31) / 32)), 64, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        } else if (T < 3072) {
            f32_rows_dot_cpasync_kernel<32, 64, 32, 3, 8, 16, 3>
                <<<dim3((unsigned) ((T + 31) / 32), (unsigned) ((N + 63) / 64)), 128, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        } else {
            f32_rows_dot_cpasync_kernel<48, 64, 16, 4, 8, 16, 3>
                <<<dim3((unsigned) ((T + 47) / 48), (unsigned) ((N + 63) / 64)), 128, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        }
    } else {
        f32_rows_dot_kernel<<<dim3((unsigned) ((T + FD_T - 1) / FD_T), (unsigned) ((N + FD_N - 1) / FD_N)), 128, 0,
                              (cudaStream_t) stream>>>(x, w, y, T, N, K);
    }
    check("f32_rows_dot");
}

void gdn_gating_proj(const float* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream) {
    if (T <= 0) return;
    if ((HV != 48 && HV != 32) || K % (32 * GP_AHEAD * GP_S) != 0) {
        basalt::log::error("basalt", "gdn_gating_proj: HV %lld K %lld", (long long) HV, (long long) K);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((T + GP_TT - 1) / GP_TT), 1, GP_S);
    if (HV == 32) gdn_gating_proj_kernel<float, 32><<<grid, 128, 0, (cudaStream_t) stream>>>(x, w_ab, dt, ssm_a, gate, beta, T, K);
    else gdn_gating_proj_kernel<float, 48><<<grid, 128, 0, (cudaStream_t) stream>>>(x, w_ab, dt, ssm_a, gate, beta, T, K);
    check("gdn_gating_proj");
}
void gdn_gating_proj(const uint16_t* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream) {
    if (T <= 0) return;
    if ((HV != 48 && HV != 32) || K % (32 * GP_AHEAD * GP_S) != 0) {
        basalt::log::error("basalt", "gdn_gating_proj: HV %lld K %lld", (long long) HV, (long long) K);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((T + GP_TT - 1) / GP_TT), 1, GP_S);
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x);
    if (HV == 32) gdn_gating_proj_kernel<__nv_bfloat16, 32><<<grid, 128, 0, (cudaStream_t) stream>>>(xb, w_ab, dt, ssm_a, gate, beta, T, K);
    else gdn_gating_proj_kernel<__nv_bfloat16, 48><<<grid, 128, 0, (cudaStream_t) stream>>>(xb, w_ab, dt, ssm_a, gate, beta, T, K);
    check("gdn_gating_proj");
}

namespace {
// Each pair's inverse frequency and the magnitude correction, once on the host in double.  Unscaled: theta^(-2i/rot).
// Scaled: ggml's rope_yarn on the frequency instead of the angle (the angle is the position times it): the
// interpolated frequency freq_scale theta^(-2i/rot), blended toward the trained one by the ramp at pair i times
// ext_factor; cos and sin times mscale.
RopeSpec rope_tables(const RopeSpec& rope) {
    RopeSpec r = rope;
    const RopeScaling& sc = rope.scaling;
    if (sc.type == RopeScalingType::None) {
        for (int i = 0; i < rope.rot / 2; ++i) r.inv_freq[i] = (float) std::pow((double) rope.theta, -2.0 * (double) i / (double) rope.rot);
        return r;
    }
    const double fs = sc.freq_scale();
    double cd[2];
    sc.corr_dims(rope.rot, cd);
    for (int i = 0; i < rope.rot / 2; ++i) {
        const double extrap = std::pow((double) rope.theta, -2.0 * (double) i / (double) rope.rot);
        const double mix = sc.ext_factor != 0 ? (double) rope_yarn_ramp((float) cd[0], (float) cd[1], i) * sc.ext_factor : 0.0;
        r.inv_freq[i] = (float) (fs * extrap * (1.0 - mix) + extrap * mix);
    }
    r.mscale = (float) sc.mscale();
    return r;
}
}  // namespace

void attn_qk_prepare(const float* q_full, const float* k, const float* v, const float* q_norm, const float* k_norm,
                     float eps, const RopeSpec& rope, const int32_t* pos, int64_t T, int n_head, int n_kv,
                     float* q_out, uint16_t* k_cache, uint16_t* v_cache, int64_t cell0, void* stream, int hd, bool gated,
                     int64_t cap, const int32_t* cell0_dev, KvInt8 q8, KvFar far_kv) {
    if (T <= 0) return;
    if (rope.rot <= 0 || rope.rot > hd || rope.rot % 2 || (hd != 128 && hd != 256)) {
        basalt::log::error("basalt", "attn_qk_prepare: a rotary width of %d in %d-wide heads", rope.rot, hd);
        std::exit(1);
    }
    const dim3 grid((unsigned) T, (unsigned) (n_head + n_kv));
    const int qs = gated ? 2 * hd : hd;
    const RopeSpec r = rope_tables(rope);
    if (hd == 256)
        launch_pdl(attn_qk_prepare_kernel<256>, grid, dim3(256), 0, (cudaStream_t) stream, q_full, k, v, q_norm, k_norm, eps, r,
                   pos, n_head, n_kv, q_out, (__half*) k_cache, (__half*) v_cache, cell0, qs, cap, cell0_dev, q8, far_kv,
                   NoPrepSegs{});
    else
        launch_pdl(attn_qk_prepare_kernel<128>, grid, dim3(128), 0, (cudaStream_t) stream, q_full, k, v, q_norm, k_norm, eps, r,
                   pos, n_head, n_kv, q_out, (__half*) k_cache, (__half*) v_cache, cell0, qs, cap, cell0_dev, q8, far_kv,
                   NoPrepSegs{});
    check("attn_qk_prepare");
}

void attn_qk_prepare_segs_dev(const float* q_full, const float* k, const float* v, const float* q_norm, const float* k_norm,
                              float eps, const RopeSpec& rope, const int32_t* pos, int rows, int n_head, int n_kv,
                              float* q_out, const AttnBatchMeta* meta, const AttnSegKv* kv, int kv_stride, void* stream) {
    if (rows <= 0 || !meta || !kv || kv_stride < 1 || rope.rot <= 0 || rope.rot > 256 || rope.rot % 2) {
        basalt::log::error("basalt", "attn_qk_prepare_segs_dev: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) rows, (unsigned) (n_head + n_kv));
    const RopeSpec r = rope_tables(rope);
    const DevPrepSegs segs{meta, kv, kv_stride};
    launch_pdl(attn_qk_prepare_kernel<256, float, float, DevPrepSegs>, grid, dim3(256), 0, (cudaStream_t) stream, q_full, k, v,
               q_norm, k_norm, eps, r, pos, n_head, n_kv, q_out, (__half*) nullptr, (__half*) nullptr, (int64_t) 0, 512,
               (int64_t) 0, (const int32_t*) nullptr, KvInt8{}, KvFar{}, segs);
    check("attn_qk_prepare_segs_dev");
}

void attn_qk_prepare_segs(const float* q_full, const float* k, const float* v, const float* q_norm, const float* k_norm,
                          float eps, const RopeSpec& rope, const int32_t* pos, int n_head, int n_kv, float* q_out,
                          const PrepSegs& segs, void* stream, int hd, bool gated, int64_t cap) {
    if (segs.n < 1 || segs.n > kWindowSegsMax || segs.row0[segs.n] <= 0 || rope.rot <= 0 || rope.rot > hd || rope.rot % 2 ||
        (hd != 128 && hd != 256)) {
        basalt::log::error("basalt", "attn_qk_prepare_segs: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) segs.row0[segs.n], (unsigned) (n_head + n_kv));
    const RopeSpec r = rope_tables(rope);
    const int qs = gated ? 2 * hd : hd;
    if (hd == 256)
        launch_pdl(attn_qk_prepare_kernel<256, float, float, PrepSegs>, grid, dim3(256), 0, (cudaStream_t) stream, q_full, k, v,
                   q_norm, k_norm, eps, r, pos, n_head, n_kv, q_out, (__half*) nullptr, (__half*) nullptr, (int64_t) 0, qs, cap,
                   (const int32_t*) nullptr, KvInt8{}, KvFar{}, segs);
    else
        launch_pdl(attn_qk_prepare_kernel<128, float, float, PrepSegs>, grid, dim3(128), 0, (cudaStream_t) stream, q_full, k, v,
                   q_norm, k_norm, eps, r, pos, n_head, n_kv, q_out, (__half*) nullptr, (__half*) nullptr, (int64_t) 0, qs, cap,
                   (const int32_t*) nullptr, KvInt8{}, KvFar{}, segs);
    check("attn_qk_prepare_segs");
}

void attn_qk_prepare_bf16(const uint16_t* q_full, const uint16_t* k, const uint16_t* v, const float* q_norm, const float* k_norm,
                          float eps, const RopeSpec& rope, const int32_t* pos, int64_t T, int n_head, int n_kv, uint16_t* q_out,
                          int64_t cell0, void* stream, KvInt8 q8, uint16_t* k_cache, uint16_t* v_cache, KvFar far_kv,
                          int hd, bool gated) {
    if (T <= 0) return;
    if (rope.rot <= 0 || rope.rot > hd || rope.rot % 2 || (hd != 128 && hd != 256)) {
        basalt::log::error("basalt", "attn_qk_prepare_bf16: a rotary width of %d in %d-wide heads", rope.rot, hd);
        std::exit(1);
    }
    const dim3 grid((unsigned) T, (unsigned) (n_head + n_kv));
    const RopeSpec r = rope_tables(rope);
    const __nv_bfloat16* qf = reinterpret_cast<const __nv_bfloat16*>(q_full);
    const __nv_bfloat16* kk = reinterpret_cast<const __nv_bfloat16*>(k);
    const __nv_bfloat16* vv = reinterpret_cast<const __nv_bfloat16*>(v);
    const int qs = gated ? 2 * hd : hd;
    if (hd == 256)
        launch_pdl(attn_qk_prepare_kernel<256, __nv_bfloat16, __nv_bfloat16>, grid, dim3(256), 0, (cudaStream_t) stream, qf, kk, vv,
                   q_norm, k_norm, eps, r, pos, n_head, n_kv, reinterpret_cast<__nv_bfloat16*>(q_out), (__half*) k_cache,
                   (__half*) v_cache, cell0, qs, (int64_t) 0, (const int32_t*) nullptr, q8, far_kv, NoPrepSegs{});
    else
        launch_pdl(attn_qk_prepare_kernel<128, __nv_bfloat16, __nv_bfloat16>, grid, dim3(128), 0, (cudaStream_t) stream, qf, kk, vv,
                   q_norm, k_norm, eps, r, pos, n_head, n_kv, reinterpret_cast<__nv_bfloat16*>(q_out), (__half*) k_cache,
                   (__half*) v_cache, cell0, qs, (int64_t) 0, (const int32_t*) nullptr, q8, far_kv, NoPrepSegs{});
    check("attn_qk_prepare_bf16");
}

void dyn_conv2(const float* x, const float* dyn, int64_t ld_dyn, const float* base, float* out, int64_t T, int64_t H,
               int group, void* stream, const WindowSegs* segs) {
    if (T <= 0) return;
    launch_pdl(dyn_conv2_kernel<0>, blocks_for(T * H), dim3(256), 0, (cudaStream_t) stream, x, dyn, ld_dyn, base, out,
               (uint16_t*) nullptr, T, H, group, segs ? *segs : WindowSegs{});
    check("dyn_conv2");
}

void dyn_conv2_add(const float* x, const float* dyn, int64_t ld_dyn, const float* base, float* out, int64_t T, int64_t H,
                   int group, void* stream, const WindowSegs* segs) {
    if (T <= 0) return;
    launch_pdl(dyn_conv2_kernel<1>, blocks_for(T * H), dim3(256), 0, (cudaStream_t) stream, x, dyn, ld_dyn, base, out,
               (uint16_t*) nullptr, T, H, group, segs ? *segs : WindowSegs{});
    check("dyn_conv2_add");
}

void dyn_conv2_bf16(const float* x, const float* dyn, int64_t ld_dyn, const float* base, void* out, int64_t T, int64_t H,
                    int group, void* stream, const WindowSegs* segs) {
    if (T <= 0) return;
    launch_pdl(dyn_conv2_kernel<2>, blocks_for(T * H), dim3(256), 0, (cudaStream_t) stream, x, dyn, ld_dyn, base,
               (float*) nullptr, (uint16_t*) out, T, H, group, segs ? *segs : WindowSegs{});
    check("dyn_conv2_bf16");
}

void candidate_path(const float* lp_rows, int stride, int top, const float* h, const uint16_t* pred, const uint16_t* succ,
                    int rank, const int32_t* anchor, int n, int32_t* ids, float* conf, const CandidateDraw& draw,
                    void* stream, const float* u_scale, const float* c_scale, float* pairs, const SelectorRows& sel) {
    if (n <= 0) return;
    if (top <= 0 || top > 64 || rank <= 0 || rank % 32 || rank > 1024) {
        basalt::log::error("basalt", "candidate_path: %d candidates of rank %d", top, rank);
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (pairs != nullptr && n <= 65535) {   // the positions are the pair launch's grid height
        launch_pdl(candidate_pairs_kernel, dim3((unsigned) top, (unsigned) n), dim3((unsigned) (std::min(top, 32) * 32)), 0, st,
                   lp_rows, stride, top, h, pred, succ, rank, anchor, pairs, sel);
        launch_pdl(candidate_walk_kernel, dim3(1), dim3(kWalkThreads), 0, st, lp_rows, stride, top, anchor, n, (const float*) pairs, ids,
                   conf, draw, u_scale, c_scale);
    } else {
        candidate_path_kernel<<<1, rank, 0, st>>>(lp_rows, stride, top, h, pred, succ, rank, anchor, n, ids, conf, draw,
                                                  u_scale, c_scale, 0, 0, 0, 0, sel);
    }
    check("candidate_path");
}

size_t candidate_path_pair_floats(int n, int top) { return (size_t) n * top * top; }

void candidate_path_slots(const float* lp_rows, int stride, int top, const float* h, const uint16_t* pred,
                          const uint16_t* succ, int rank, const int32_t* anchor, int n, int32_t* ids, float* conf, int nslots,
                          int64_t lp_slot, int64_t h_slot, int64_t anchor_slot, int64_t out_slot, void* stream,
                          const SelectorRows& sel, const CandidateDraw* draws) {
    if (n <= 0 || nslots <= 0) return;
    if (top <= 0 || top > 64 || rank <= 0 || rank % 32 || rank > 1024) {
        basalt::log::error("basalt", "candidate_path_slots: %d candidates of rank %d", top, rank);
        std::exit(1);
    }
    candidate_path_kernel<<<nslots, rank, 0, (cudaStream_t) stream>>>(
        lp_rows, stride, top, h, pred, succ, rank, anchor, n, ids, conf, CandidateDraw{}, nullptr, nullptr, lp_slot, h_slot,
        anchor_slot, out_slot, sel, draws);
    check("candidate_path_slots");
}

__global__ void candidate_tree_kernel(const float* __restrict__ lp_rows, int stride, int top, const float* __restrict__ h,
                                      const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ, int rank,
                                      const int32_t* __restrict__ anchor, int max_depth, int n_nodes,
                                      DraftTree* __restrict__ out, const float* __restrict__ u_scale,
                                      const float* __restrict__ c_scale) {
    extern __shared__ float ph[];   // [rank]
    __shared__ float edge_s[64];
    __shared__ float best_score[32];
    __shared__ int best_index[32];
    __shared__ float pool_score[32 * 64];
    __shared__ int32_t pool_tok[32 * 64];
    __shared__ uint8_t pool_active[32 * 64];
    __shared__ float node_score[32];
    __shared__ float node_edge_p[32];
    __shared__ int32_t node_tok[32];
    __shared__ int32_t node_par[32];
    __shared__ int32_t node_dep[32];
    __shared__ int32_t expand_tok;
    __shared__ int32_t expand_dep;
    __shared__ float expand_base;

    const int r = threadIdx.x, lane = r & 31, warp = r >> 5, warps = blockDim.x >> 5;
    for (int i = r; i < n_nodes * top; i += blockDim.x) pool_active[i] = 0;
    if (r == 0) {
        node_tok[0] = *anchor;
        node_par[0] = -1;
        node_dep[0] = 0;
        node_score[0] = 0.0f;
        node_edge_p[0] = 1.0f;
        expand_tok = node_tok[0];
        expand_dep = 0;
        expand_base = 0.0f;
    }
    __syncthreads();

    auto expand_node = [&](int node_idx) {
        const int p = expand_dep;
        const int32_t prev = expand_tok;
        const float* row = lp_rows + (size_t) p * stride;
        ph[r] = prev >= 0 ? __uint_as_float((uint32_t) pred[(size_t) prev * rank + r] << 16) * h[(size_t) p * rank + r] : 0.0f;
        __syncthreads();
        for (int k = warp; k < top; k += warps) {
            const int32_t cand = __float_as_int(row[2 + 2 * k]);
            float v = 0.0f;
            if (cand >= 0) {
                for (int i = lane; i < rank; i += 32)
                    v += ph[i] * __uint_as_float((uint32_t) succ[(size_t) cand * rank + i] << 16);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) {
                const float us = u_scale ? u_scale[p] : 1.0f;
                const float cs = c_scale ? c_scale[p] : 1.0f;
                edge_s[k] = cand >= 0 ? us * row[3 + 2 * k] + cs * v : -INFINITY;
            }
        }
        __syncthreads();
        if (r == 0) {
            float m = -INFINITY;
            for (int k = 0; k < top; ++k)
                if (!isnan(edge_s[k]) && edge_s[k] > m) m = edge_s[k];
            float z = 0.0f;
            if (isfinite(m)) {
                for (int k = 0; k < top; ++k)
                    if (isfinite(edge_s[k])) z += expf(edge_s[k] - m);
            }
            const float lse = (isfinite(m) && z > 0.0f) ? m + logf(z) : 0.0f;
            const int base_idx = node_idx * top;
            for (int k = 0; k < top; ++k) {
                const int32_t cand = __float_as_int(row[2 + 2 * k]);
                if (cand >= 0 && isfinite(edge_s[k])) {
                    pool_score[base_idx + k] = expand_base + (edge_s[k] - lse);
                    pool_tok[base_idx + k] = cand;
                    pool_active[base_idx + k] = 1;
                } else {
                    pool_active[base_idx + k] = 0;
                }
            }
        }
        __syncthreads();
    };

    if (max_depth > 0 && n_nodes > 1) expand_node(0);

    for (int node = 1; node < n_nodes; ++node) {
        float score = -INFINITY;
        int index = -1;
        for (int idx = r; idx < node * top; idx += blockDim.x) {
            if (pool_active[idx] && pool_score[idx] > score) {
                score = pool_score[idx];
                index = idx;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_score = __shfl_xor_sync(0xffffffffu, score, offset);
            const int other_index = __shfl_xor_sync(0xffffffffu, index, offset);
            if (other_index >= 0 && (other_score > score || (other_score == score && (index < 0 || other_index < index)))) {
                score = other_score;
                index = other_index;
            }
        }
        if (lane == 0) {
            best_score[warp] = score;
            best_index[warp] = index;
        }
        __syncthreads();
        if (r == 0) {
            int best_idx = -1;
            float best_s = -INFINITY;
            for (int w = 0; w < warps; ++w) {
                const int idx = best_index[w];
                if (idx >= 0 && (best_score[w] > best_s || (best_score[w] == best_s && (best_idx < 0 || idx < best_idx)))) {
                    best_s = best_score[w];
                    best_idx = idx;
                }
            }
            if (best_idx >= 0) {
                pool_active[best_idx] = 0;
                const int par = best_idx / top;
                node_tok[node] = pool_tok[best_idx];
                node_par[node] = par;
                node_dep[node] = node_dep[par] + 1;
                node_score[node] = best_s;
                node_edge_p[node] = expf(best_s - node_score[par]);
            } else {
                node_tok[node] = 0;
                node_par[node] = 0;
                node_dep[node] = 1;
                node_score[node] = -INFINITY;
                node_edge_p[node] = 0.0f;
            }
            expand_tok = node_tok[node];
            expand_dep = node_dep[node];
            expand_base = node_score[node];
        }
        __syncthreads();
        if (node + 1 < n_nodes && expand_dep < max_depth) expand_node(node);
    }

    if (r == 0) {
        out->n_nodes = n_nodes;
        uint32_t m[32];
        for (int i = 0; i < n_nodes; ++i) {
            out->tokens[i] = node_tok[i];
            out->parent[i] = node_par[i];
            out->depth[i] = node_dep[i];
            out->edge_p[i] = node_edge_p[i];
            m[i] = (i == 0) ? 1u : (m[node_par[i]] | (1u << i));
            out->mask[i] = m[i];
        }
    }
}

void candidate_tree(const float* lp_rows, int stride, int top, const float* h, const uint16_t* pred, const uint16_t* succ,
                    int rank, const int32_t* anchor, int max_depth, int n_nodes, DraftTree* out, void* stream,
                    const float* u_scale, const float* c_scale) {
    if (n_nodes <= 0 || n_nodes > 32 || top <= 0 || top > 64 || rank <= 0 || rank % 32 || rank > 1024) {
        basalt::log::error("basalt", "candidate_tree: invalid n_nodes=%d top=%d rank=%d", n_nodes, top, rank);
        std::exit(1);
    }
    candidate_tree_kernel<<<1, rank, (size_t) rank * sizeof(float), (cudaStream_t) stream>>>(
        lp_rows, stride, top, h, pred, succ, rank, anchor, max_depth, n_nodes, out, u_scale, c_scale);
    check("candidate_tree");
}

__global__ void compact_tree_rec_kernel(float* __restrict__ dacc, int H, float* __restrict__ rec_h,
                                        float* __restrict__ rec_qkv, float* __restrict__ rec_gate,
                                        float* __restrict__ rec_beta, int n_gdn, int batch_stride, int C, int HV,
                                        TreePath path) {
    const int bi = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (bi < n_gdn) {
        const size_t bc = (size_t) bi * batch_stride * C;
        const size_t bv = (size_t) bi * batch_stride * HV;
        for (int k = 1; k < path.len; ++k) {
            const int src = path.idx[k];
            if (src != k) {
                for (int i = tid; i < C; i += blockDim.x) {
                    rec_h[bc + (size_t) k * C + i] = rec_h[bc + (size_t) src * C + i];
                    rec_qkv[bc + (size_t) k * C + i] = rec_qkv[bc + (size_t) src * C + i];
                }
                for (int i = tid; i < HV; i += blockDim.x) {
                    rec_gate[bv + (size_t) k * HV + i] = rec_gate[bv + (size_t) src * HV + i];
                    rec_beta[bv + (size_t) k * HV + i] = rec_beta[bv + (size_t) src * HV + i];
                }
            }
            __syncthreads();
        }
    } else if (dacc != nullptr) {
        for (int k = 1; k < path.len; ++k) {
            const int src = path.idx[k];
            if (src != k) {
                for (int i = tid; i < H; i += blockDim.x)
                    dacc[(size_t) k * H + i] = dacc[(size_t) src * H + i];
            }
            __syncthreads();
        }
    }
}

void compact_tree_rec(float* dacc, int H, float* rec_h, float* rec_qkv, float* rec_gate, float* rec_beta, int n_gdn,
                      int batch_stride, int C, int HV, TreePath path, void* stream) {
    if (path.len <= 1) return;
    compact_tree_rec_kernel<<<(unsigned) (n_gdn + 1), 256, 0, (cudaStream_t) stream>>>(
        dacc, H, rec_h, rec_qkv, rec_gate, rec_beta, n_gdn, batch_stride, C, HV, path);
    check("compact_tree_rec");
}

__global__ void compact_tree_kv_kernel(KvCompactPlan plan, int64_t pos0, TreePath path) {
    const int bi = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    uint8_t* base = plan.ptr[bi];
    const size_t st = plan.stride[bi];
    const uint32_t nb = plan.bytes[bi];
    const bool aligned4 = (((uintptr_t) base | st | nb) & 3u) == 0;
    for (int k = 1; k < path.len; ++k) {
        const int src = path.idx[k];
        if (src != k) {
            uint8_t* dst_p = base + (size_t) (pos0 + k) * st;
            const uint8_t* src_p = base + (size_t) (pos0 + src) * st;
            if (aligned4) {
                uint32_t* d4 = reinterpret_cast<uint32_t*>(dst_p);
                const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src_p);
                const uint32_t n4 = nb >> 2;
                for (uint32_t i = (uint32_t) tid; i < n4; i += (uint32_t) blockDim.x) d4[i] = s4[i];
            } else {
                for (uint32_t i = (uint32_t) tid; i < nb; i += (uint32_t) blockDim.x) dst_p[i] = src_p[i];
            }
        }
        __syncthreads();
    }
}

void compact_tree_kv(const KvCompactPlan& plan, int64_t pos0, TreePath path, void* stream) {
    if (path.len <= 1 || plan.n_planes <= 0) return;
    compact_tree_kv_kernel<<<(unsigned) plan.n_planes, 256, 0, (cudaStream_t) stream>>>(plan, pos0, path);
    check("compact_tree_kv");
}

__global__ void tree_verify_sample_kernel(const float* __restrict__ logits, int n_vocab, int T,
                                          const DraftTree* __restrict__ tree, const int32_t* __restrict__ fallback_picks,
                                          float temperature, uint64_t seed, uint64_t counter,
                                          TreeVerifyOut* __restrict__ out) {
    __shared__ float s_red[8];
    __shared__ int32_t s_children[32];
    __shared__ int32_t s_child_tok[32];
    __shared__ float s_child_q[32];
    __shared__ int32_t s_n_children;
    __shared__ int32_t s_cur;
    __shared__ int32_t s_acc_child;
    __shared__ int32_t s_done;
    __shared__ float s_max_l;
    __shared__ float s_inv_z;
    __shared__ float s_res_mass;
    __shared__ float s_thr;
    __shared__ int32_t s_bonus;
    __shared__ float s_thread_sum[256];

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float inv_t = 1.0f / temperature;
    if (tid == 0) {
        s_cur = 0;
        s_done = 0;
        out->len = 0;
    }
    __syncthreads();

    for (int step = 0; step < T; ++step) {
        if (s_done) break;
        const int cur = s_cur;
        if (tid == 0) {
            out->path[step] = cur;
            int nc = 0;
            for (int c = cur + 1; c < T; ++c) {
                if (tree->parent[c] == cur) {
                    s_children[nc] = c;
                    s_child_tok[nc] = tree->tokens[c];
                    s_child_q[nc] = tree->edge_p[c];
                    ++nc;
                }
            }
            s_n_children = nc;
            if (nc == 0) {
                out->tokens[step] = fallback_picks[cur];
                out->len = step + 1;
                s_done = 1;
            }
        }
        __syncthreads();
        if (s_done) break;

        const float* row = logits + (size_t) cur * (size_t) n_vocab;
        float mx = -INFINITY;
        for (int i = tid; i < n_vocab; i += 256) mx = fmaxf(mx, row[i]);
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) s_red[warp] = mx;
        __syncthreads();
        if (tid == 0) {
            float m = -INFINITY;
            for (int w = 0; w < 8; ++w) m = fmaxf(m, s_red[w]);
            s_max_l = m;
        }
        __syncthreads();

        const float max_l = s_max_l;
        float z = 0.0f;
        for (int i = tid; i < n_vocab; i += 256) z += expf((row[i] - max_l) * inv_t);
        for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
        if (lane == 0) s_red[warp] = z;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_inv_z = tot > 0.0f ? 1.0f / tot : 0.0f;
            const int nc = s_n_children;
            const uint64_t ctr = counter + (uint64_t) tree->depth[cur];
            int acc = -1;
            for (int j = 0; j < nc; ++j) {
                const int32_t tok = s_child_tok[j];
                const float p_c = expf((row[tok] - max_l) * inv_t) * s_inv_z;
                const float q_c = s_child_q[j];
                const float u = philox_uniform(seed, ctr, kPhiloxKeep + (uint32_t) j);
                if (q_c > 0.0f && (p_c >= q_c || u * q_c < p_c)) {
                    acc = s_children[j];
                    break;
                }
            }
            s_acc_child = acc;
            if (acc >= 0) {
                out->tokens[step] = tree->tokens[acc];
                out->len = step + 1;
                s_cur = acc;
            }
        }
        __syncthreads();
        if (s_acc_child >= 0) continue;

        // No child accepted: draw bonus token from residual max(p(i) - q_children(i), 0)
        const int nc = s_n_children;
        const float inv_z = s_inv_z;
        auto q_of = [&](int i) {
            float q = 0.0f;
            for (int j = 0; j < nc; ++j)
                if (s_child_tok[j] == i) q += s_child_q[j];
            return q;
        };
        float my_mass = 0.0f;
        for (int i = tid; i < n_vocab; i += 256) {
            const float p = expf((row[i] - max_l) * inv_t) * inv_z;
            my_mass += fmaxf(p - q_of(i), 0.0f);
        }
        s_thread_sum[tid] = my_mass;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int t = 0; t < 256; ++t) tot += s_thread_sum[t];
            s_res_mass = tot;
            const uint64_t ctr = counter + (uint64_t) tree->depth[cur];
            s_thr = philox_uniform(seed, ctr) * tot;
            s_bonus = fallback_picks[cur];
        }
        __syncthreads();
        if (s_res_mass > 0.0f) {
            if (tid == 0) {
                float prefix = 0.0f;
                int chosen_t = 255;
                for (int t = 0; t < 256; ++t) {
                    if (prefix + s_thread_sum[t] >= s_thr) { chosen_t = t; break; }
                    prefix += s_thread_sum[t];
                }
                float rem = s_thr - prefix;
                for (int i = chosen_t; i < n_vocab; i += 256) {
                    const float p = expf((row[i] - max_l) * inv_t) * inv_z;
                    const float r = fmaxf(p - q_of(i), 0.0f);
                    if (r > 0.0f) {
                        s_bonus = i;
                        if (rem <= r) break;
                        rem -= r;
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            out->tokens[step] = s_bonus;
            out->len = step + 1;
            s_done = 1;
        }
        __syncthreads();
    }
}

void tree_verify_sample(const float* logits, int n_vocab, int T, const DraftTree* tree, const int32_t* fallback_picks,
                        float temperature, uint64_t seed, uint64_t counter, TreeVerifyOut* out, void* stream) {
    if (T <= 0 || T > 32) return;
    tree_verify_sample_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        logits, n_vocab, T, tree, fallback_picks, temperature, seed, counter, out);
    check("tree_verify_sample");
}

void attn_gate(const float* attn, const float* q_full, float* out, int64_t T, int n_head, void* stream) {
    const int64_t n = T * n_head * HD;
    if (n <= 0) return;
    attn_gate_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out, n, n_head);
    check("attn_gate");
}

void attn_gate_e4m3(const float* attn, const float* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<float><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(attn, q_full, n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_e4m3(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, __nv_bfloat16><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn), reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_e4m3(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        attn, reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_bf16(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_bf16: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, __nv_bfloat16, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn), reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, nullptr,
        nullptr, reinterpret_cast<__nv_bfloat16*>(out), rowmax);
    check("attn_gate_bf16");
}
void attn_gate_bf16(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_bf16: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, float, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        attn, reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, nullptr, nullptr,
        reinterpret_cast<__nv_bfloat16*>(out), rowmax);
    check("attn_gate_bf16");
}

// ---- q8_1 activations back to fp32 ------------------------------------------------------------------------------
// A projection that multiplies fp32 activations by BF16 rows needs the values the q8_1 paths multiply, not the mix's
// own fp32 output: dequantizing the blocks keeps a BF16-weight path comparable with a Q8_0 one bit for bit, at the
// cost of one pass over the rows.
__global__ void dequant_q8_1_rows_kernel(const block_q8_1* __restrict__ xq, float* __restrict__ out, long long n) {
    const long long i = (long long) blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= n) return;
    const block_q8_1* b = xq + (i >> 5);
    out[i] = __half2float(b->data.d) * (float) b->qs[i & 31];
}

void dequant_q8_1_rows(const void* xq, float* out, int64_t n, void* stream) {
    if (xq == nullptr || out == nullptr || n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    dequant_q8_1_rows_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const block_q8_1*>(xq), out, (long long) n);
    check("dequant_q8_1_rows");
}

}  // namespace basalt::kernels
