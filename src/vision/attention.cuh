// src/vision/attention.cuh - tiled bidirectional attention for fp16 queries, keys and values.
#pragma once

#include "basalt/backend/cuda/turing/turing_copy.cuh"
#include "basalt/backend/cuda/turing/turing_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::vision::attention {

constexpr int BQ = 64, BK = 64;

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float (&cf)[4] = *reinterpret_cast<float (*)[4]>(c);
    const uint32_t (&af)[4] = *reinterpret_cast<const uint32_t (*)[4]>(a);
    basalt::backend::cuda::turing::mma_m16n8k16_f32_f16_emu(cf, af, b0, b1);
#else
    (void) c;
    (void) a;
    (void) b0;
    (void) b1;
#endif
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void cp_wait_0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

// One block-wide copy. For a short key tile use a valid source and zero fill inactive vectors.
template <int Width, int Stride>
__device__ __forceinline__ void stage_tile(__half* dst, const __half* src, int first, int end) {
    constexpr int cols = Width / 8;
#pragma unroll
    for (int i = (int) threadIdx.x; i < BK * cols; i += 128) {
        const int row = i / cols, col = (i % cols) * 8;
        const bool ok = first + row < end;
        const auto* from = ok ? src + (size_t) (first + row) * Width + col : src;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const uint32_t to = (uint32_t) __cvta_generic_to_shared(dst + row * Stride + col);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(to), "l"(from), "r"(ok ? 16 : 0) : "memory");
#elif defined(__CUDA_ARCH__)
        __half* d = dst + row * Stride + col;
        if (ok) basalt::backend::cuda::turing::sync_copy_16(d, from);
        else *reinterpret_cast<uint4*>(d) = make_uint4(0u, 0u, 0u, 0u);
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void store_pair(__nv_bfloat16* out, float a, float b) {
    *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(a, b);
}

__device__ __forceinline__ void store_pair(float* out, float a, float b) {
    *reinterpret_cast<float2*>(out) = make_float2(a, b);
}

// One head, four warps of 16 queries. Keys span a whole frame or one window. The output starts at out_begin.
// Q.K uses all HDP (zero-padded) columns. P.V writes only the HD real columns.
template <int HD, int HDP, class Out>
__device__ __forceinline__ void run(const __half* Q, const __half* K, const __half* V, Out* O, int n, int heads, int h,
                                    int q0, int q_end, int k_begin, int k_end, int out_begin, float scale_log2) {
    static_assert(HDP % 16 == 0 && HD % 8 == 0 && HD <= HDP);
    constexpr int DS = HDP + 8;              // shared-memory row stride (halves), conflict-free
    constexpr int KS = HDP / 16, NT = HD / 8, CH = HDP / 8;
    const int OW = heads * HD;
    __shared__ __align__(16) __half sQ[BQ * DS], sK[BK * DS], sV[BK * DS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tg = lane & 3;
    const __half* Qh = Q + (size_t) h * n * HDP;
    const __half* Kh = K + (size_t) h * n * HDP;
    const __half* Vh = V + (size_t) h * n * HDP;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < BQ * CH; i += 128) {
        const int r = i / CH, c = i % CH;
        *reinterpret_cast<uint4*>(&sQ[r * DS + c * 8]) =
            q0 + r < q_end ? *reinterpret_cast<const uint4*>(Qh + (size_t) (q0 + r) * HDP + c * 8) : zero4;
    }
    __syncthreads();
    uint32_t qa[KS][4];
    const int r0 = warp * 16 + gq;
#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
        qa[kk][0] = *reinterpret_cast<const uint32_t*>(&sQ[r0 * DS + kk * 16 + tg * 2]);
        qa[kk][1] = *reinterpret_cast<const uint32_t*>(&sQ[(r0 + 8) * DS + kk * 16 + tg * 2]);
        qa[kk][2] = *reinterpret_cast<const uint32_t*>(&sQ[r0 * DS + kk * 16 + tg * 2 + 8]);
        qa[kk][3] = *reinterpret_cast<const uint32_t*>(&sQ[(r0 + 8) * DS + kk * 16 + tg * 2 + 8]);
    }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    stage_tile<HDP, DS>(sK, Kh, k_begin, k_end);
    for (int k0 = k_begin; k0 < k_end; k0 += BK) {
        // Wait for K and finish reading the previous V before starting the V copy alongside Q.K.
        cp_wait_0();
        __syncthreads();
        stage_tile<HDP, DS>(sV, Vh, k0, k_end);
        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk)
#pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
                // Two eight-key B fragments. Each pair of matrices spans the same sixteen head columns.
                const int row = nt * 8 + (lane & 7) + (lane >> 4) * 8;
                const int col = kk * 16 + ((lane >> 3) & 1) * 8;
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(&sK[row * DS + col]);
                uint32_t b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                mma16816(s[nt], qa[kk], b0, b1);
                mma16816(s[nt + 1], qa[kk], b2, b3);
            }
        // Wait for V and finish reading K. Copy the next K during softmax and P.V.
        cp_wait_0();
        __syncthreads();
        if (k0 + BK < k_end) stage_tile<HDP, DS>(sK, Kh, k0 + BK, k_end);
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = k0 + nt * 8 + tg * 2 + (e & 1);
                s[nt][e] = key < k_end ? s[nt][e] * scale_log2 : -INFINITY;
                if (e < 2) mx0 = fmaxf(mx0, s[nt][e]); else mx1 = fmaxf(mx1, s[nt][e]);
            }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
        }
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = exp2f(m0 - mn0), al1 = exp2f(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - mn0);
            s[nt][1] = exp2f(s[nt][1] - mn0);
            s[nt][2] = exp2f(s[nt][2] - mn1);
            s[nt][3] = exp2f(s[nt][3] - mn1);
            sum0 += s[nt][0] + s[nt][1];
            sum1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * al0 + sum0;
        l1 = l1 * al1 + sum1;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            o[dt][0] *= al0; o[dt][1] *= al0;
            o[dt][2] *= al1; o[dt][3] *= al1;
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[4];
            a[0] = pack_half2(s[2 * kt][0], s[2 * kt][1]);
            a[1] = pack_half2(s[2 * kt][2], s[2 * kt][3]);
            a[2] = pack_half2(s[2 * kt + 1][0], s[2 * kt + 1][1]);
            a[3] = pack_half2(s[2 * kt + 1][2], s[2 * kt + 1][3]);
#pragma unroll
            for (int dt = 0; dt < NT - 1; dt += 2) {
                const int row = kt * 16 + (lane & 15), col = (dt + (lane >> 4)) * 8;
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(&sV[row * DS + col]);
                uint32_t b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                mma16816(o[dt], a, b0, b1);
                mma16816(o[dt + 1], a, b2, b3);
            }
            if constexpr (NT % 2) {
                constexpr int dt = NT - 1;
                uint32_t b0, b1;
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(&sV[(kt * 16 + (lane & 15)) * DS + dt * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(addr));
                mma16816(o[dt], a, b0, b1);
            }
        }
    }
#pragma unroll
    for (int o2 = 1; o2 <= 2; o2 <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const int ra = q0 + warp * 16 + gq, rb = ra + 8;
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) {
        const int col = h * HD + dt * 8 + tg * 2;
        if (ra < q_end) store_pair(O + (size_t) (ra - out_begin) * OW + col, o[dt][0] * i0, o[dt][1] * i0);
        if (rb < q_end) store_pair(O + (size_t) (rb - out_begin) * OW + col, o[dt][2] * i1, o[dt][3] * i1);
    }
}

}  // namespace basalt::vision::attention
