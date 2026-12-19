// src/models/museglimmer/kernels/stq_dense.cu - dense STQ-Trellis (PAIR1) decode kernels for Muse Glimmer:
// scratch carving, input/output/SwiGLU stages, T = 1..4 NARROW and T = 5..8 WIDE band-pair kernels, and public API.
// Weight-stationary T = 9..64 kernels live in stq_dense_ws.cu so every TU stays compact and compiles quickly.
// All T in 1..64 execute the exact same per-warp K-block partition (NWARP = 4), the exact same mma.m16n8k16
// accumulation order, and the exact same warp reduction order, guaranteeing bit-identical rows across T and position.
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "stq_dense_internal.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
using namespace stq_detail;

void check_cuda(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

struct Carve {
    uintptr_t base = 0;
    size_t at = 0;
    template<class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void carve_decode(Carve& c, StqDecodeScratch& s, int rows, int64_t max_k, int64_t max_out) {
    s.max_rows = rows;
    s.max_k = max_k;
    s.max_out = max_out;
    s.act_hi = c.take<uint16_t>((size_t) rows * (size_t) max_k);
    s.act_lo = c.take<uint16_t>((size_t) rows * (size_t) max_k);
    s.act_inv = c.take<float>((size_t) rows * (size_t) (max_k / kHad));
    s.inner_u = c.take<float>(2u * (size_t) rows * (size_t) max_out);
}

void carve_prompt(Carve& c, StqPromptScratch& s, int rows, int64_t max_e, int64_t max_f) {
    s.max_rows = rows;
    s.max_e = max_e;
    s.max_f = max_f;
    s.hi_in = c.take<uint16_t>(2u * (size_t) rows * (size_t) max_e);
    s.inv_in = c.take<float>(2u * (size_t) rows * (size_t) (max_e / kHad));
    s.hi_down = c.take<uint16_t>((size_t) rows * (size_t) max_f);
    s.inv_down = c.take<float>((size_t) rows * (size_t) (max_f / kHad));
    s.u_gu = c.take<float>(2u * (size_t) rows * (size_t) StqPromptScratch::kStripRows);
}

// Compile-time vs runtime PAIR1 decoder policies so one stage body serves static (n = 40/48/56/64) and dynamic rates.
template<int N>
struct StaticDecodePolicy {
    using LW = StaticPairWin<N>;
    static constexpr bool kStatic = true;
    static constexpr int kN = N;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DenseRowsArgs&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
};

template<int KIND>
struct DynDecodePolicy {
    using LW = DynPairWin<KIND>;
    static constexpr bool kStatic = false;
    static constexpr int kN = 0;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DenseRowsArgs& a,
                                                uint32_t (&af)[4]) {
        lw.frag(w, a.mult, a.mask0, a.mask1, af);
    }
};

// ---- Stage 1: input Hadamard-128 + hi/lo split (single matrix or dual gate+up) ---------------------------------------

__device__ __forceinline__ void dense_in_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                               const void* x, bool x_bf16, const uint16_t* suh0, const uint16_t* suh1,
                                               __half* hi, __half* lo, float* inv, int K, int T) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int nb = K / kHad;
    const int m = (int) bx / nb, b = (int) bx % nb;
    const int t = (int) by, i = b * kHad + (int) tx;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, (int) tx);
    split128_hilo(v, smax, hi, lo, inv, (size_t) m * (size_t) T + (size_t) t, K, b, tx);
}

__global__ void __launch_bounds__(kHad) stq_dense_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                            const uint16_t* suh1, __half* hi, __half* lo, float* inv,
                                                            int K, int T) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    dense_in_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, x, x_bf16, suh0, suh1, hi, lo, inv, K, T);
}

// ---- Stage 2a: T = 1..4 NARROW band-pair (32 outputs/block, 2-stage cp.async.cg, 1 mma/tile) --------------------------

template<class Policy>
__device__ __forceinline__ void narrow_stage(const DenseRowsArgs& a, unsigned bx, int warp, int lane,
                                             float (*part)[kDecodeWarps][4][16], uint32_t (*wsmem)[2][256]) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const LW lw = Policy::make(lane, n);
    const int pbands = a.rows / 32, m = (int) bx / pbands, pb = (int) bx % pbands;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) n;

    bk::pdl_launch_dependents();
    auto issue_half = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        uint4* dst4 = (uint4*) wsmem[warp][stage];
        if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
        }
        cp_async_commit();
    };
    if (b0 < b1) issue_half(0, 2 * b0);
    bk::pdl_wait();

    const size_t row0 = (size_t) m * (size_t) a.T;
    const int gid = lane >> 2, tig = lane & 3;
    const int eb = gid & 3, ec0 = (2 * tig) & 3, ec1 = ec0 + 1;
    const size_t xrow = (row0 + (size_t) min(eb, a.T - 1)) * (size_t) a.K;
    const uint2* __restrict__ xh = (const uint2*) ((gid >= 4 ? a.lo : a.hi) + xrow) + tig;
    const float* __restrict__ inv0 = a.inv + (row0 + (size_t) min(ec0, a.T - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = a.inv + (row0 + (size_t) min(ec1, a.T - 1)) * (size_t) nb;

    float rh0[4] = {0.f, 0.f, 0.f, 0.f};
    float rh1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                uint2 h[4];
                if constexpr (Policy::kStatic) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                }
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[warp][stage];
                auto body = [&](int i, uint2 hv) {
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    Policy::frag(lw, w0, a, af);
                    mma16816(dh0, af, hv.x, hv.y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    Policy::frag(lw, w0, a, af);
                    mma16816(dh1, af, hv.x, hv.y);
                };
                if constexpr (Policy::kStatic) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) body(i, h[i]);
                } else {
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) body(i, __ldg(xh + 32 * b + 16 * half + 4 * i));
                }
                __syncwarp();
                stage ^= 1;
            }
            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rh0[j] = fmaf(dh0[j], j & 1 ? s1 : s0, rh0[j]);
                rh1[j] = fmaf(dh1[j], j & 1 ? s1 : s0, rh1[j]);
            }
        }
    }
    float run0[4], run1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        run0[j] = rh0[j] + __shfl_xor_sync(0xffffffffu, rh0[j], 2);
        run1[j] = rh1[j] + __shfl_xor_sync(0xffffffffu, rh1[j], 2);
    }
    if (tig < 2) {
        if (ec0 < a.T) {
            part[0][warp][ec0][gid] = run0[0];
            part[0][warp][ec0][gid + 8] = run0[2];
            part[1][warp][ec0][gid] = run1[0];
            part[1][warp][ec0][gid + 8] = run1[2];
        }
        if (ec1 < a.T) {
            part[0][warp][ec1][gid] = run0[1];
            part[0][warp][ec1][gid + 8] = run0[3];
            part[1][warp][ec1][gid] = run1[1];
            part[1][warp][ec1][gid + 8] = run1[3];
        }
    }
    __syncthreads();
    float* om = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    for (int idx = (int) threadIdx.x; idx < 32 * a.T; idx += 32 * kDecodeWarps) {
        const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
        float v = part[s2][0][c][o16];
#pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) v += part[s2][w][c][o16];
        om[(size_t) c * (size_t) a.rows + 32 * pb + o] = v;
    }
}

template<class Policy>
__global__ void __launch_bounds__(32 * kDecodeWarps, 6) stq_dense_narrow_kernel(DenseRowsArgs a) {
    __shared__ float part[2][kDecodeWarps][4][16];
    alignas(16) __shared__ uint32_t wsmem[kDecodeWarps][2][256];
    narrow_stage<Policy>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, part, wsmem);
}

// ---- Stage 2b: T = 5..8 WIDE band-pair (32 outputs/block, 2-stage cp.async.cg, 1-pass hi+lo, STACK:0) ---------------

template<class Policy>
__device__ __forceinline__ void wide_stage(const DenseRowsArgs& a, unsigned bx, int warp, int lane,
                                           float (*part)[kDecodeWarps][8][16], uint32_t (*wsmem)[2][256]) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const LW lw = Policy::make(lane, n);
    const int pbands = a.rows / 32, m = (int) bx / pbands, pb = (int) bx % pbands;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) n;

    bk::pdl_launch_dependents();
    auto issue_half = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        uint4* dst4 = (uint4*) wsmem[warp][stage];
        if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
        }
        cp_async_commit();
    };
    if (b0 < b1) issue_half(0, 2 * b0);
    bk::pdl_wait();

    const size_t row0 = (size_t) m * (size_t) a.T;
    const int gid = lane >> 2, tig = lane & 3;
    const int eb = gid, ec0 = 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + (size_t) min(eb, a.T - 1)) * (size_t) a.K;
    const uint2* __restrict__ xh = (const uint2*) (a.hi + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (a.lo + xrow) + tig;
    const float* __restrict__ inv0 = a.inv + (row0 + (size_t) min(ec0, a.T - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = a.inv + (row0 + (size_t) min(ec1, a.T - 1)) * (size_t) nb;

    float run0[4] = {0.f, 0.f, 0.f, 0.f};
    float run1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        float rh0[4] = {0.f, 0.f, 0.f, 0.f};
        float rl0[4] = {0.f, 0.f, 0.f, 0.f};
        float* p0 = &part[0][warp][0][0];
        float* p1 = &part[1][warp][0][0];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p0[j * 32 + lane] = 0.f;
            p1[j * 32 + lane] = 0.f;
        }
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dl0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
            float dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[warp][stage];
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const uint2 hv = __ldg(xh + 32 * b + 16 * half + 4 * i);
                    const uint2 lv = __ldg(xl + 32 * b + 16 * half + 4 * i);
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    Policy::frag(lw, w0, a, af);
                    mma16816(dh0, af, hv.x, hv.y);
                    mma16816(dl0, af, lv.x, lv.y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    Policy::frag(lw, w0, a, af);
                    mma16816(dh1, af, hv.x, hv.y);
                    mma16816(dl1, af, lv.x, lv.y);
                }
                __syncwarp();
                stage ^= 1;
            }
            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = j & 1 ? s1 : s0;
                rh0[j] = fmaf(dh0[j], sc, rh0[j]);
                rl0[j] = fmaf(dl0[j], sc, rl0[j]);
                p0[j * 32 + lane] = fmaf(dh1[j], sc, p0[j * 32 + lane]);
                p1[j * 32 + lane] = fmaf(dl1[j], sc, p1[j * 32 + lane]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            run0[j] = rh0[j] + rl0[j];
            run1[j] = p0[j * 32 + lane] + p1[j * 32 + lane];
        }
        __syncwarp();
    }
    if (ec0 < a.T) {
        part[0][warp][ec0][gid] = run0[0];
        part[0][warp][ec0][gid + 8] = run0[2];
        part[1][warp][ec0][gid] = run1[0];
        part[1][warp][ec0][gid + 8] = run1[2];
    }
    if (ec1 < a.T) {
        part[0][warp][ec1][gid] = run0[1];
        part[0][warp][ec1][gid + 8] = run0[3];
        part[1][warp][ec1][gid] = run1[1];
        part[1][warp][ec1][gid + 8] = run1[3];
    }
    __syncthreads();
    float* om = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    for (int idx = (int) threadIdx.x; idx < 32 * a.T; idx += 32 * kDecodeWarps) {
        const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
        float v = part[s2][0][c][o16];
#pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) v += part[s2][w][c][o16];
        om[(size_t) c * (size_t) a.rows + 32 * pb + o] = v;
    }
}

template<class Policy>
__global__ void __launch_bounds__(32 * kDecodeWarps, 5) stq_dense_wide_kernel(DenseRowsArgs a) {
    __shared__ float part[2][kDecodeWarps][8][16];
    alignas(16) __shared__ uint32_t wsmem[kDecodeWarps][2][256];
    wide_stage<Policy>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, part, wsmem);
}

// ---- Stage 3: output Hadamard-128 * svh (Store, SwiGLU, or fused SwiGLU + down input Hadamard/split) -----------------

__device__ __forceinline__ void dense_out_stage(unsigned bx, unsigned by, unsigned tx, float* sm,
                                                const float* u, const uint16_t* svh, float* y, int rows, int64_t ld_y) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) by, i = (int) bx * kHad + (int) tx;
    const float v = fwht128(u[(size_t) t * (size_t) rows + (size_t) i], sm, (int) tx);
    y[(size_t) t * (size_t) ld_y + (size_t) i] = v * __half2float(__ushort_as_half(svh[i]));
}

__global__ void __launch_bounds__(kHad) stq_dense_out_kernel(const float* u, const uint16_t* svh, float* y, int rows,
                                                             int64_t ld_y) {
    __shared__ float sm[kHad];
    dense_out_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, u, svh, y, rows, ld_y);
}

__device__ __forceinline__ void dense_swiglu_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                                   const float* ug, const float* uu, const uint16_t* svh_g,
                                                   const uint16_t* svh_u, uint16_t* act_h, float* y_f32,
                                                   const uint16_t* down_suh, __half* down_hi, __half* down_lo,
                                                   float* down_inv, int rows) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) by, i = (int) bx * kHad + (int) tx;
    const float gv = fwht128(ug[(size_t) t * (size_t) rows + (size_t) i], sm, (int) tx) * __half2float(__ushort_as_half(svh_g[i]));
    const float uv = fwht128(uu[(size_t) t * (size_t) rows + (size_t) i], sm, (int) tx) * __half2float(__ushort_as_half(svh_u[i]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (act_h) act_h[(size_t) t * (size_t) rows + (size_t) i] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (y_f32) y_f32[(size_t) t * (size_t) rows + (size_t) i] = h;
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[i])), sm, (int) tx);
        split128_hilo(dv, smax, down_hi, down_lo, down_inv, (size_t) t, rows, (int) bx, tx);
    }
}

__global__ void __launch_bounds__(kHad) stq_dense_swiglu_kernel(const float* ug, const float* uu, const uint16_t* svh_g,
                                                                const uint16_t* svh_u, uint16_t* act_h, float* y_f32,
                                                                const uint16_t* down_suh, __half* down_hi, __half* down_lo,
                                                                float* down_inv, int rows) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    dense_swiglu_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, ug, uu, svh_g, svh_u, act_h, y_f32, down_suh,
                       down_hi, down_lo, down_inv, rows);
}

void launch_rows(const DenseRowsArgs& a, cudaStream_t st) {
    if (a.T >= 9) {
        launch_dense_ws(a, st);
        check_cuda("stq_dense_ws");
        return;
    }
    const dim3 grd((unsigned) (a.n_mat * (a.rows / 32)));
    const dim3 blk(32 * kDecodeWarps);
    if (a.T <= 4) {
        switch (a.n) {
            case 40: bk::launch_pdl(stq_dense_narrow_kernel<StaticDecodePolicy<40>>, grd, blk, 0, st, a); break;
            case 48: bk::launch_pdl(stq_dense_narrow_kernel<StaticDecodePolicy<48>>, grd, blk, 0, st, a); break;
            case 56: bk::launch_pdl(stq_dense_narrow_kernel<StaticDecodePolicy<56>>, grd, blk, 0, st, a); break;
            case 64: bk::launch_pdl(stq_dense_narrow_kernel<StaticDecodePolicy<64>>, grd, blk, 0, st, a); break;
            default:
                if (a.n <= 42) bk::launch_pdl(stq_dense_narrow_kernel<DynDecodePolicy<1>>, grd, blk, 0, st, a);
                else bk::launch_pdl(stq_dense_narrow_kernel<DynDecodePolicy<2>>, grd, blk, 0, st, a);
                break;
        }
    } else {
        switch (a.n) {
            case 40: bk::launch_pdl(stq_dense_wide_kernel<StaticDecodePolicy<40>>, grd, blk, 0, st, a); break;
            case 48: bk::launch_pdl(stq_dense_wide_kernel<StaticDecodePolicy<48>>, grd, blk, 0, st, a); break;
            case 56: bk::launch_pdl(stq_dense_wide_kernel<StaticDecodePolicy<56>>, grd, blk, 0, st, a); break;
            case 64: bk::launch_pdl(stq_dense_wide_kernel<StaticDecodePolicy<64>>, grd, blk, 0, st, a); break;
            default:
                if (a.n <= 42) bk::launch_pdl(stq_dense_wide_kernel<DynDecodePolicy<1>>, grd, blk, 0, st, a);
                else bk::launch_pdl(stq_dense_wide_kernel<DynDecodePolicy<2>>, grd, blk, 0, st, a);
                break;
        }
    }
    check_cuda("stq_dense_rows");
}

void validate_mat(const StqDenseMat& m, int T, const StqDecodeScratch& sc) {
    if (!m.trellis || !m.suh || !m.svh) throw std::invalid_argument("stq_dense: null matrix pointer");
    if (m.rows <= 0 || m.K <= 0 || m.rows % kHad != 0 || m.K % kHad != 0)
        throw std::invalid_argument("stq_dense: shape not divisible by 128");
    if (m.rate_n < 24 || m.rate_n > 64 || (m.rate_n & 1))
        throw std::invalid_argument("stq_dense: invalid PAIR1 rate_n");
    if (T < 1 || T > 64 || T > sc.max_rows) throw std::invalid_argument("stq_dense: T outside 1..max_rows");
    if (m.K > sc.max_k || m.rows > sc.max_out) throw std::invalid_argument("stq_dense: scratch too small");
}

DenseRowsArgs make_rows_args(const StqDenseMat& m0, const StqDenseMat* m1, int T, const StqDecodeScratch&,
                             float* out_u, const __half* hi, const __half* lo, const float* inv) {
    const PairRow pr = pair_row(m0.rate_n);
    DenseRowsArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.hi = hi;
    a.lo = lo;
    a.inv = inv;
    a.out = out_u;
    a.K = (int) m0.K;
    a.rows = (int) m0.rows;
    a.T = T;
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    return a;
}

}  // namespace

size_t stq_decode_scratch_bytes(int rows, int64_t max_k, int64_t max_out) {
    Carve c;
    StqDecodeScratch s;
    carve_decode(c, s, rows, max_k, max_out);
    return c.at;
}

void stq_decode_scratch_init(StqDecodeScratch& s, void* base, int rows, int64_t max_k, int64_t max_out) {
    Carve c{reinterpret_cast<uintptr_t>(base), 0};
    carve_decode(c, s, rows, max_k, max_out);
}

size_t stq_prompt_scratch_bytes(int rows, int64_t max_e, int64_t max_f) {
    Carve c;
    StqPromptScratch s;
    carve_prompt(c, s, rows, max_e, max_f);
    return c.at;
}

void stq_prompt_scratch_init(StqPromptScratch& s, void* base, int rows, int64_t max_e, int64_t max_f) {
    Carve c{reinterpret_cast<uintptr_t>(base), 0};
    carve_prompt(c, s, rows, max_e, max_f);
}

void stq_dense_prepare_device() {
    // All dense decode and prompt kernels use <= 40 KiB static shared memory (below the 48 KiB default limit);
    // explicit dynamic shared memory attributes are reserved here should a future variant exceed 48 KiB.
}

void stq_dense_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int T,
                    const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(m, T, sc);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    __half* lo = reinterpret_cast<__half*>(sc.act_lo);
    bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) (m.K / kHad), (unsigned) T), dim3(kHad), 0, st, x, x_bf16,
                   m.suh, m.suh, hi, lo, sc.act_inv, (int) m.K, T);
    check_cuda("stq_dense_in");
    launch_rows(make_rows_args(m, nullptr, T, sc, sc.inner_u, hi, lo, sc.act_inv), st);
    bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) T), dim3(kHad), 0, st, sc.inner_u,
                   m.svh, y, (int) m.rows, ld_y);
    check_cuda("stq_dense_out");
}

void stq_dense_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, uint16_t* act_h,
                      float* y_f32, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_swiglu: gate/up shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    __half* lo = reinterpret_cast<__half*>(sc.act_lo);
    bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) T), dim3(kHad), 0, st, x,
                   x_bf16, gate.suh, up.suh, hi, lo, sc.act_inv, (int) gate.K, T);
    check_cuda("stq_dense_in_gu");
    float* ug = sc.inner_u;
    float* uu = sc.inner_u + (size_t) T * (size_t) gate.rows;
    if (gate.rate_n == up.rate_n) {
        launch_rows(make_rows_args(gate, &up, T, sc, sc.inner_u, hi, lo, sc.act_inv), st);
    } else {
        launch_rows(make_rows_args(gate, nullptr, T, sc, ug, hi, lo, sc.act_inv), st);
        launch_rows(make_rows_args(up, nullptr, T, sc, uu, hi + (size_t) T * (size_t) gate.K,
                                   lo + (size_t) T * (size_t) gate.K,
                                   sc.act_inv + (size_t) T * (size_t) (gate.K / kHad)),
                    st);
    }
    bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (gate.rows / kHad), (unsigned) T), dim3(kHad), 0, st, ug,
                   uu, gate.svh, up.svh, act_h, y_f32, nullptr, nullptr, nullptr, nullptr, (int) gate.rows);
    check_cuda("stq_dense_swiglu");
}

void stq_dense_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                   float* y, int64_t ld_y, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    validate_mat(down, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_mlp: gate/up/down shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    __half* lo = reinterpret_cast<__half*>(sc.act_lo);
    bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) T), dim3(kHad), 0, st, x,
                   x_bf16, gate.suh, up.suh, hi, lo, sc.act_inv, (int) gate.K, T);
    check_cuda("stq_dense_in_mlp");
    float* ug = sc.inner_u;
    float* uu = sc.inner_u + (size_t) T * (size_t) gate.rows;
    if (gate.rate_n == up.rate_n) {
        launch_rows(make_rows_args(gate, &up, T, sc, sc.inner_u, hi, lo, sc.act_inv), st);
    } else {
        launch_rows(make_rows_args(gate, nullptr, T, sc, ug, hi, lo, sc.act_inv), st);
        launch_rows(make_rows_args(up, nullptr, T, sc, uu, hi + (size_t) T * (size_t) gate.K,
                                   lo + (size_t) T * (size_t) gate.K,
                                   sc.act_inv + (size_t) T * (size_t) (gate.K / kHad)),
                    st);
    }
    bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (gate.rows / kHad), (unsigned) T), dim3(kHad), 0, st, ug,
                   uu, gate.svh, up.svh, nullptr, nullptr, down.suh, hi, lo, sc.act_inv, (int) gate.rows);
    check_cuda("stq_dense_swiglu_down_in");
    launch_rows(make_rows_args(down, nullptr, T, sc, sc.inner_u, hi, lo, sc.act_inv), st);
    bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) T), dim3(kHad), 0, st,
                   sc.inner_u, down.svh, y, (int) down.rows, ld_y);
    check_cuda("stq_dense_down_out");
}

}  // namespace basalt::models::museglimmer
