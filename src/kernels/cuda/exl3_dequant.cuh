// src/kernels/cuda/exl3_dequant.cuh - the dequantizer of exl3_kernels.cu: the kernel that rebuilds a matrix in its
// original basis as fp16, and the shared-memory setup of its launches.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "exl3_rows.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

// One 128 x 128 block (input block kb, output block nb) of matrix M in the original basis: all the tile's 128 rows in
// shared memory at once, a row's 129 floats apart so a warp's lanes, which take neighbouring rows, fall in different
// banks.  Four passes, each with every thread busy: the 64 trellis tiles decoded with the inputs' stage of 1; the
// inputs' stages 2 to 16; the inputs' stages 32 and 64 with the outputs' stages 1 to 4; the outputs' stages 8 to 32
// with 64, whose pairing of rows r and r + 64, the scales and fp16(suh * svh * value / 128) finish in registers.
constexpr int kDqRow = kHad + 1;
constexpr int kDqHalf = kHad / 2;   // outputs a half
constexpr int kDqT = 512;           // threads a block
constexpr size_t kDqSmem = (size_t) kHad * kDqRow * sizeof(float);   // the tile's rows

constexpr int kDqBatch = 4;   // experts one dequantizer launch covers

// One matrix of one expert: its trellis, its two scale vectors and where its rows go.  A launch covers the gate and up
// matrices of up to kDqBatch experts, or their downs, so one launch has enough tiles to fill the SMs (a single
// expert's gate and up are 200 tiles, about one per SM).
struct DqMat {
    const uint32_t* w;
    const __half* suh;
    const __half* svh;
    uint16_t* dst;
    int n_in, n_out, row_mul, row_add;
    int nkb, blocks, base;   // input blocks, tiles, and this matrix's first tile in the launch
};

struct DqArgs {
    DqMat m[2 * kDqBatch];
    int nm;
};

// the butterflies of stages 1 .. n / 2 over v[0], v[step], .. (n values)
template<int N>
__device__ __forceinline__ void dq_bfly(float* v, int step = 1) {
#pragma unroll
    for (int h = 1; h < N; h <<= 1)
#pragma unroll
        for (int m = 0; m < N; ++m)
            if (!(m & h)) {
                const float a = v[m * step], c = v[(m + h) * step];
                v[m * step] = a + c;
                v[(m + h) * step] = a - c;
            }
}

// Passes 1-3: decode the 64 trellis tiles into sm with input stages 1..64 and output stages 1..4.
template<int K2, int N>
__device__ __forceinline__ void exl3_dequant_had_passes(const uint32_t* __restrict__ w, int n_in, int kb, int nb,
                                                        float* sm) {
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kt_n = n_in / 16;
    {   // the tile's 64 tiles over the warps; a lane's inputs r0, r0 + 1 and r0 + 8, r0 + 9 are stage 1's pairs
        const int r0 = (lane & 3) * 2;
#pragma unroll 1
        for (int j = warp; j < 64; j += kDqT / 32) {
            const int kt = j & 7, n8 = j >> 3;
            const uint32_t* tp = w + band_words<K2, N>(8 * nb + n8, kt_n) + (size_t) (8 * kb + kt) * tile_stride<K2, N>();
            uint32_t st[8];
            states8<K2, N>(tp, lane, st);
            float* o = sm + (16 * n8 + (lane >> 2)) * kDqRow + 16 * kt + r0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a, c;
                if constexpr (N) {
                    constexpr PairRow p = pair_row(N);
                    const uint32_t bits = pair_bits(st[2 * i + 1], p.mult, p.rot, p.mask0, p.mask1);
                    a = __half2float(__ushort_as_half((unsigned short) (bits & 0xffffu)));
                    c = __half2float(__ushort_as_half((unsigned short) (bits >> 16)));
                } else {
                    a = mul1(st[2 * i]);
                    c = mul1(st[2 * i + 1]);
                }
                float* e = o + (i >> 1) * 8 * kDqRow + (i & 1) * 8;
                e[0] = a + c;
                e[1] = a - c;
            }
        }
    }
    __syncthreads();
    {   // the inputs' stages 2 to 16: a row's 8 groups of 16 values 2 apart, the tile's 1024 groups two a thread
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = t + kDqT * u;
            const int g = idx >> 7;
            float* e = sm + (idx & 127) * kDqRow + (g & 1) + ((g >> 1) << 5);
            float v[16];
#pragma unroll
            for (int m = 0; m < 16; ++m) v[m] = e[2 * m];
            dq_bfly<16>(v);
#pragma unroll
            for (int m = 0; m < 16; ++m) e[2 * m] = v[m];
        }
    }
    __syncthreads();
    {   // 8 outputs x 4 inputs 32 apart: the inputs' stages 32 and 64, then the outputs' stages 1 to 4
        float* e = sm + (t >> 5) * 8 * kDqRow + (t & 31);
        float v[32];   // [input][output]
#pragma unroll
        for (int m = 0; m < 32; ++m) v[m] = e[(m & 7) * kDqRow + (m >> 3) * 32];
#pragma unroll
        for (int r = 0; r < 8; ++r) dq_bfly<4>(v + r, 8);
#pragma unroll
        for (int c = 0; c < 4; ++c) dq_bfly<8>(v + 8 * c);
#pragma unroll
        for (int m = 0; m < 32; ++m) e[(m & 7) * kDqRow + (m >> 3) * 32] = v[m];
    }
    __syncthreads();
}

template<int K2, int N>
__device__ void exl3_dequant_stage(const DqMat& M, int kb, int nb) {
    const uint32_t* __restrict__ w = M.w;
    const __half* __restrict__ suh = M.suh;
    const __half* __restrict__ svh = M.svh;
    uint16_t* __restrict__ dst = M.dst;
    const int n_in = M.n_in, row_mul = M.row_mul, row_add = M.row_add;
    extern __shared__ float sm[];   // [output of the tile][input], rows kDqRow apart
    const int t = threadIdx.x;
    exl3_dequant_had_passes<K2, N>(w, n_in, kb, nb, sm);
#pragma unroll
    for (int i = 0; i < 2; ++i) {   // an input's 16 outputs 8 apart: stages 8 to 32, then 64, the scales, the rounding
        const int idx = t + kDqT * i;
        const int k = idx & 127, j = idx >> 7;
        float v[16];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            v[m] = sm[(8 * m + j) * kDqRow + k];
            v[8 + m] = sm[(kDqHalf + 8 * m + j) * kDqRow + k];
        }
        dq_bfly<8>(v);
        dq_bfly<8>(v + 8);
        const int c = kb * kHad + k;
        const float sc = __half2float(suh[c]);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = nb * kHad + 8 * m + j;
            const float a = v[m], b = v[8 + m];
            const float v0 = (a + b) * 0.0078125f * sc * __half2float(svh[r]);
            const float v1 = (a - b) * 0.0078125f * sc * __half2float(svh[r + kDqHalf]);
            dst[(size_t) (r * row_mul + row_add) * n_in + c] = __half_as_ushort(__float2half(v0));
            dst[(size_t) ((r + kDqHalf) * row_mul + row_add) * n_in + c] = __half_as_ushort(__float2half(v1));
        }
    }
}

template<int K2, int N>
__global__ void __launch_bounds__(kDqT) exl3_dequant_kernel(DqArgs a) {
    int i = 0;   // the matrix this tile belongs to (the launch's tiles are one flat list)
    while (i + 1 < a.nm && blockIdx.x >= a.m[i].base + a.m[i].blocks) ++i;
    const DqMat& M = a.m[i];
    const int idx = (int) blockIdx.x - M.base;
    exl3_dequant_stage<K2, N>(M, idx % M.nkb, idx / M.nkb);
}

// the tile's rows are more than the 48 KiB a block may take statically: ask for them as dynamic shared memory (per device)
template<int K2, int N>
void set_smem() {
    int dev = 0;
    (void) cudaGetDevice(&dev);
    static std::atomic<uint64_t> done_mask{0};
    if (dev >= 0 && dev < 64 && (done_mask.load(std::memory_order_acquire) & (1ull << dev))) return;
    (void) cudaFuncSetAttribute((const void*) exl3_dequant_kernel<K2, N>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int) kDqSmem);
    check("exl3 dequantizer shared memory");
    if (dev >= 0 && dev < 64) done_mask.fetch_or(1ull << dev, std::memory_order_release);
}

// Device-driven batch dequantization directly into block_mxfp8 ([4 B UE8M0 scales | 128 B E4M3 codes] = 132 B).
struct DqMxfp8Args {
    const void* const* blobs;
    const int32_t* bounds;
    uint8_t* dst;
    size_t mat_stride, single_mat_bytes, w_off0, w_off1, vec_off0, vec_off1;
    int n_in, n_out, nkb, tiles_per_mat, n_mats;
};

template<int K2, int N>
__device__ void exl3_dequant_mxfp8_stage(const uint32_t* __restrict__ w, const __half* __restrict__ suh,
                                         const __half* __restrict__ svh, uint8_t* __restrict__ dst_mat,
                                         int n_in, int nkb, int kb, int nb) {
    extern __shared__ float sm[];   // [output of the tile][input], rows kDqRow apart (129 is odd!)
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    exl3_dequant_had_passes<K2, N>(w, n_in, kb, nb, sm);
    float out0[2][8], out1[2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {   // Pass 4: finish output stages 8..64 + scales into registers
        const int idx = t + kDqT * i;
        const int k = idx & 127, j = idx >> 7;
        float v[16];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            v[m] = sm[(8 * m + j) * kDqRow + k];
            v[8 + m] = sm[(kDqHalf + 8 * m + j) * kDqRow + k];
        }
        dq_bfly<8>(v);
        dq_bfly<8>(v + 8);
        const int c = kb * kHad + k;
        const float sc = __half2float(suh[c]);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = nb * kHad + 8 * m + j;
            const float a = v[m], b = v[8 + m];
            out0[i][m] = (a + b) * 0.0078125f * sc * __half2float(svh[r]);
            out1[i][m] = (a - b) * 0.0078125f * sc * __half2float(svh[r + kDqHalf]);
        }
    }
    __syncthreads();
    // Restage at stride kHad (128 floats = 512 B, 16B-aligned) so Pass 5 can issue conflict-free float4 loads.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = t + kDqT * i;
        const int k = idx & 127, j = idx >> 7;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            sm[(8 * m + j) * kHad + k] = out0[i][m];
            sm[(kDqHalf + 8 * m + j) * kHad + k] = out1[i][m];
        }
    }
    __syncthreads();
    // Pass 5: each warp packs one row of 128 floats (4 x 32-element MXFP8 blocks) into block_mxfp8.
#pragma unroll 1
    for (int rw = warp; rw < kHad; rw += kDqT / 32) {
        const float4 xv = *reinterpret_cast<const float4*>(sm + rw * kHad + 4 * lane);
        const float x0 = xv.x, x1 = xv.y, x2 = xv.z, x3 = xv.w;
        float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

        // Exact integer-bit UE8M0: 448 = 1.75 * 2^8 (mantissa threshold 0x600000), sb = 254 -> 2^-127 = 0x00400000.
        uint8_t sb = 0u;
        float inv = 0.0f;
        if (amax > 0.0f) {
            const uint32_t au = __float_as_uint(amax);
            const int exp = (int) ((au >> 23) & 0xFFu);
            int e = exp > 0 ? exp - 135 + (((au & 0x7FFFFFu) > 0x600000u) ? 1 : 0) : -127;
            if (e < -127) e = -127;
            if (e > 127) e = 127;
            sb = (uint8_t) (e + 127);
            inv = sb == 254u ? __uint_as_float(0x00400000u) : __uint_as_float((uint32_t) (254u - sb) << 23);
        }

        const uint16_t p0 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(x0 * inv, x1 * inv), __NV_SATFINITE, __NV_E4M3);
        const uint16_t p1 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(x2 * inv, x3 * inv), __NV_SATFINITE, __NV_E4M3);
        uint8_t* blk = dst_mat + ((size_t) (nb * kHad + rw) * nkb + kb) * 132u;
        *reinterpret_cast<uint32_t*>(blk + 4 + 4 * lane) = (uint32_t) p0 | ((uint32_t) p1 << 16);

        const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t) sb, 0);
        const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t) sb, 8);
        const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t) sb, 16);
        const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t) sb, 24);
        if (lane == 0)
            *reinterpret_cast<uint32_t*>(blk) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

template<int K2, int N>
__global__ void __launch_bounds__(kDqT) exl3_dequant_mxfp8_kernel(DqMxfp8Args a) {
    const int ei = (int) blockIdx.y;
    if (a.bounds && a.bounds[ei + 1] <= a.bounds[ei]) return;
    const uint8_t* b = (const uint8_t*) a.blobs[ei];
    if (!b) return;
    const int mat = (a.n_mats == 2 && (int) blockIdx.x >= a.tiles_per_mat) ? 1 : 0;
    const int idx = (int) blockIdx.x - mat * a.tiles_per_mat;
    const int kb = idx % a.nkb, nb = idx / a.nkb;
    const uint32_t* w = (const uint32_t*) (b + (mat ? a.w_off1 : a.w_off0));
    const __half* vec = (const __half*) (b + (mat ? a.vec_off1 : a.vec_off0));
    uint8_t* dst_mat = a.dst + (size_t) ei * a.mat_stride + (size_t) mat * a.single_mat_bytes;
    exl3_dequant_mxfp8_stage<K2, N>(w, vec, vec + a.n_in, dst_mat, a.n_in, a.nkb, kb, nb);
}

template<int K2, int N>
void set_smem_mxfp8() {
    int dev = 0;
    (void) cudaGetDevice(&dev);
    static std::atomic<uint64_t> done_mask{0};
    if (dev >= 0 && dev < 64 && (done_mask.load(std::memory_order_acquire) & (1ull << dev))) return;
    (void) cudaFuncSetAttribute((const void*) exl3_dequant_mxfp8_kernel<K2, N>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int) kDqSmem);
    check("exl3 dequantizer mxfp8 shared memory");
    if (dev >= 0 && dev < 64) done_mask.fetch_or(1ull << dev, std::memory_order_release);
}

}  // namespace
}  // namespace basalt::kernels
