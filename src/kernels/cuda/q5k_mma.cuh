// src/kernels/cuda/q5k_mma.cuh - the Q5_K mmvq kernel on int8 tensor cores, mirroring
// mmvq_q5k_mma_kernel.  Each 32-value sub-block is one mma.sync m16n8k32 (A: the 5-bit
// codes as s8, B: the q8_1 codes), and the sub-block's affine (d * sc * dot - dmin * m *
// sum(q8)) combines on the integer dot.  The exact integer sum of each staged q8_1 block's
// codes is computed once per slot (8 dp4a) and kept in shared memory, so the min term
// never uses the fp16-rounded ds.y.
#pragma once

#include "iq_kernels_mma_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

template<int MT, bool Wide = false> struct K5Cfg {
    static constexpr int R = 16 * MT;                              // rows per block
    static constexpr int STAGES = MT == 1 ? 4 : 3;
    static constexpr int Seg = 2 * sizeof(block_q5_K);             // two 256-value blocks per row
    // 176-byte blocks and a 352-byte segment are 16-byte multiples, so pad is always 0 and
    // Pitch = Seg keeps three ring slots in 48 KB of static shared memory.
    static constexpr int Pitch = (Seg + 15) / 16 * 16;
    static constexpr int WBYTES = R * Pitch;                       // weight bytes of a slot
    static constexpr int SLOT = WBYTES + kGmCols * kM3ColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int SMEM = RING + kGmCols * 16 * sizeof(int); // and the staged q8 code sums
};
static_assert(K5Cfg<2, true>::SMEM <= 48 * 1024 && K5Cfg<2>::SMEM <= 48 * 1024, "static shared memory");
static_assert(K5Cfg<1>::SMEM <= 48 * 1024, "static shared memory");
static_assert(sizeof(block_q5_K) == 176, "the block this stages");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Row `bp` (a Q5_K block in shared memory), sub-block ib: the A fragment's two words (the
// 5 codes at 4t..4t+3 and at 16+4t..16+4t+3), the sub-block's 6-bit scale and min
// (get_scale_min_k4), and the block's d, dmin.  The low 4 bits come from qs (the group's
// 32 bytes, low nibble for the first 32 values, high for the second); the 5th bit is bit
// 2*(ib/2) + (ib&1) of qh[v] - qh does not advance per group.
__device__ __forceinline__ void q5k_decode(const uint8_t* bp, int ib, int t, uint32_t& lo, uint32_t& hi,
                                           int& sc, int& m, float& d, float& dmin) {
    const uint8_t* qh = bp + 16;   // 32 bytes: the 5th bit plane
    const uint8_t* qs = bp + 48;   // 128 bytes: the low 4 bits
    const int g = ib >> 1, i = ib & 1;
    const int base = g * 32;       // the group's 32 bytes in qs
    const int shift = i ? 4 : 0;
    const int hbit = 2 * g + i;
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v0 = 4 * t + k, v1 = 16 + 4 * t + k;
        w0 |= ((uint32_t) ((qs[base + v0] >> shift) & 0xF) |
               ((uint32_t) ((qh[v0] >> hbit) & 1) << 4)) << (8 * k);
        w1 |= ((uint32_t) ((qs[base + v1] >> shift) & 0xF) |
               ((uint32_t) ((qh[v1] >> hbit) & 1) << 4)) << (8 * k);
    }
    lo = w0;
    hi = w1;
    const uint8_t* scales = bp + 4;
    if (ib < 4) {
        sc = scales[ib] & 63;
        m = scales[ib + 4] & 63;
    } else {
        sc = (scales[ib + 4] & 0xF) | ((scales[ib - 4] >> 6) << 4);
        m = (scales[ib + 4] >> 4) | ((scales[ib] >> 6) << 4);
    }
    const __half2 dm = *(const __half2*) bp;
    d = __low2float(dm);
    dmin = __high2float(dm);
}
// One slot for warp w: blocks 2c and 2c + 1, sub-block w of each, i.e. the lanes L = w + 8 (kbx % 4)
// held in acc[.][IIB + s] (IIB = 2 (c & 1)).  C fragment q: row 16 mt + g (q < 2) or + 8, column 2 t + (q & 1).
template<int MT, bool Wide, int IIB>
__device__ __forceinline__ void k5_slot(float (&acc)[MT][4][4], const uint8_t* slot, const int* s_sum,
                                        int ncols, int w, int g, int t, int c, int rb) {
    using C = K5Cfg<MT, Wide>;
    const uint32_t* sx = (const uint32_t*) (slot + C::WBYTES);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int k = 8 * s + w;   // the slot's q8_1 block
        uint32_t b0 = 0, b1 = 0;
        if (g < ncols) {
            const uint32_t* xp = sx + g * kM3ColWords + 9 * k;
            b0 = xp[1 + t];
            b1 = xp[5 + t];
        }
        const float d8a = 2 * t < ncols ? __low2float(*(const half2*) (sx + (2 * t) * kM3ColWords + 9 * k)) : 0.0f;
        const float d8b =
            2 * t + 1 < ncols ? __low2float(*(const half2*) (sx + (2 * t + 1) * kM3ColWords + 9 * k)) : 0.0f;
        const int suma = 2 * t < ncols ? s_sum[(2 * t) * 16 + k] : 0;
        const int sumb = 2 * t + 1 < ncols ? s_sum[(2 * t + 1) * 16 + k] : 0;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            uint32_t a[4];
            int sc[2], m[2];
            float d[2], dmin[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int pad = Wide ? (g * rb + c * C::Seg) & 15 : 0;
                const uint8_t* bp = slot + (16 * mt + 8 * h + g) * C::Pitch + pad + (C::Seg / 2) * s;
                q5k_decode(bp, w, t, a[h], a[2 + h], sc[h], m[h], d[h], dmin[h]);
            }
            int si[4];
            gm_mma(si, a, b0, b1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {   // d * sc * dot - dmin * m * sum(q8), times the q8_1 scale
                const float d8 = (q & 1) ? d8b : d8a;
                const int ssum = (q & 1) ? sumb : suma;
                acc[mt][IIB + s][q] += d8 * (d[q >> 1] * sc[q >> 1] * (float) si[q] -
                                             dmin[q >> 1] * m[q >> 1] * (float) ssum);
            }
        }
    }
}
#endif

template<int MT, bool Wide = false>
__global__ void __launch_bounds__(256, 2) mmvq_q5k_mma_kernel(const uint8_t* __restrict__ W, size_t rb,
                                                               const block_q8_1* __restrict__ X,
                                                               float* __restrict__ y, int n_in, int n_out,
                                                               int ncols, int ld, int nc, bool split) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = K5Cfg<MT, Wide>;
    __shared__ __align__(16) uint8_t s_k5[C::SMEM];
    int* s_sum = (int*) (s_k5 + C::RING);   // [column][q8_1 block]: the exact integer sum of its codes
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * C::R;
    // split_k: this CTA owns the nc chunks starting at blockIdx.y * nc (the last CTA may own none).
    const int c0 = blockIdx.y * nc, kend = min(c0 + nc, n_in / 512);
    if (c0 >= n_in / 512) return;
    const int last = n_out - 1;   // rows past n_out stage a valid row, never stored
    const uint8_t* xb = (const uint8_t*) X;
    const size_t col_bytes = (size_t) (n_in / 32) * 36;
    const bool w4 = (((size_t) W | rb) & 3) == 0;   // every row 4-byte aligned (rb is a multiple of 4 here)
    const bool x16 = ((size_t) xb & 15) == 0;       // then so is every run of 16 q8_1 blocks
    auto issue_w = [&](int c) {
        uint8_t* d = s_k5 + (c % C::STAGES) * C::SLOT;
        const uint8_t* src = W + (size_t) c * C::Seg;
        if constexpr (Wide) {
            // Half a warp per row. The row and segment offsets are multiples of four.
            // Each group of eight rows has identical leading padding across its m16 fragments.
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int rr = tid / 16 + 16 * mt;
                const int pad = (rr * (int) rb + c * C::Seg) & 15;
                // 16-byte chunks; Seg may exceed 16 chunks (Q4_K: 288 bytes = 18 chunks).
                for (int ci = tid % 16; ci * 16 < C::Seg; ci += 16) {
                    const int left = pad + C::Seg - ci * 16;
                    if (left > 0) {
                        const uint8_t* p = src + (size_t) (row0 + rr) * rb - pad + ci * 16;
                        const unsigned addr = (unsigned) __cvta_generic_to_shared(d + rr * C::Pitch + ci * 16);
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                                     :: "r"(addr), "l"(p), "r"(min(left, 16)) : "memory");
                    }
                }
            }
        } else if (w4) {
            for (int q = tid; q < C::R * (C::Seg / 4); q += 256) {
                const int rr = q / (C::Seg / 4), wq = q - rr * (C::Seg / 4);
                gm_cp4(d + rr * C::Seg + 4 * wq, src + (size_t) min(row0 + rr, last) * rb + 4 * wq);
            }
        } else {
            for (int q = tid; q < C::R * (C::Seg / 2); q += 256) {
                const int rr = q / (C::Seg / 2), wq = q - rr * (C::Seg / 2);
                *(uint16_t*) (d + rr * C::Seg + 2 * wq) =
                    *(const uint16_t*) (src + (size_t) min(row0 + rr, last) * rb + 2 * wq);
            }
        }
    };
    auto issue_x = [&](int c) {
        uint8_t* d = s_k5 + (c % C::STAGES) * C::SLOT + C::WBYTES;
        const uint8_t* src = xb + (size_t) c * 576;
        if (Wide || x16) {
            for (int q = tid; q < ncols * 36; q += 256) {
                const int cc = q / 36, wq = q - cc * 36;
                gm_cp16(d + cc * (kM3ColWords * 4) + 16 * wq, src + cc * col_bytes + 16 * wq);
            }
        } else {
            for (int q = tid; q < ncols * 144; q += 256) {
                const int cc = q / 144, wq = q - cc * 144;
                gm_cp4(d + cc * (kM3ColWords * 4) + 4 * wq, src + cc * col_bytes + 4 * wq);
            }
        }
    };
    // weights (constant) before pdl_wait, activations after it; group 0 holds all of the first weights.
    // Commit STAGES - 1 groups unconditionally so gm_wait<STAGES - 2> forces chunk c0 to land.
#pragma unroll
    for (int c = c0; c < c0 + C::STAGES - 1; ++c)
        if (c < kend) issue_w(c);
    pdl_wait();
#pragma unroll
    for (int c = c0; c < c0 + C::STAGES - 1; ++c) {
        if (c < kend) issue_x(c);
        gm_commit();
    }
    float acc[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][i][q] = 0.0f;
    for (int c = c0; c < kend; ++c) {
        gm_wait<C::STAGES - 2>();   // slot c is here (this thread's copies) ...
        __syncthreads();            // ... and everyone's; slot (c - 1) % STAGES is free again
        if (c + C::STAGES - 1 < kend) {
            issue_w(c + C::STAGES - 1);
            issue_x(c + C::STAGES - 1);
        }
        gm_commit();
        const uint8_t* slot = s_k5 + (c % C::STAGES) * C::SLOT;
        // The exact integer sum of each staged q8_1 block's codes (the min term), once per slot.
        for (int q = tid; q < ncols * 16; q += 256) {
            const int cc = q / 16, kk = q - cc * 16;
            const uint32_t* xp = (const uint32_t*) (slot + C::WBYTES) + cc * kM3ColWords + 9 * kk;
            int ssum = 0;
#pragma unroll
            for (int j = 1; j <= 8; ++j) ssum = __dp4a((int) xp[j], 0x01010101, ssum);
            s_sum[cc * 16 + kk] = ssum;
        }
        __syncthreads();
        if (c & 1) k5_slot<MT, Wide, 2>(acc, slot, s_sum, ncols, w, g, t, c, (int) rb);
        else k5_slot<MT, Wide, 0>(acc, slot, s_sum, ncols, w, g, t, c, (int) rb);
    }
    gm_wait<0>();
    __syncthreads();
    float* s_part = (float*) s_k5;   // [column][row][9]: warp w's sum at w
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int q = 0; q < 4; ++q) {   // the butterfly's steps 16 (L and L + 16) and 8
            const int row = 16 * mt + 8 * (q >> 1) + g, col = 2 * t + (q & 1);
            const float lo = acc[mt][0][q] + acc[mt][2][q];
            const float hi = acc[mt][1][q] + acc[mt][3][q];
            s_part[(col * C::R + row) * 9 + w] = lo + hi;
        }
    __syncthreads();
    {   // steps 4, 2 and 1: lanes 0..7 -> 0..3 -> 0..1 -> 0
        const int row = tid % C::R, col = tid / C::R;
        if (col < ncols && row0 + row < n_out) {
            const float* p = s_part + (col * C::R + row) * 9;
            const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
            const float d0 = c0 + c2, d1 = c1 + c3;
            if (split) atomicAdd(&y[(size_t) col * ld + row0 + row], d0 + d1);
            else y[(size_t) col * ld + row0 + row] = d0 + d1;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();   // the host launches it only where device code for the tensor-core instructions was built
#endif
}

}  // namespace
}  // namespace basalt::kernels
