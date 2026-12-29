// src/kernels/cuda/iq_kernels_mma.cuh - the int8 tensor-core mmvq kernel of iq_mmvq.cu, for IQ3_S, IQ3_XXS,
// Q4_K and Q5_K.  (Ported from #3866, whose base file main deleted in #4969; the IQ3_XXS gate/up kernel it
// shared the file with is not needed here.)
#pragma once

#include "iq_kernels_multi.cuh"

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>
#include <type_traits>

namespace basalt::kernels {
namespace {

constexpr int kGmCols = 8;   // columns per pass: the mma's n8

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gm_cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}
__device__ __forceinline__ void gm_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void gm_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
// d = A (16 x 32 s8, row) * B (32 x 8 s8, col), C = 0: the exact int32 dots
__device__ __forceinline__ void gm_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
// the 4 sign bits of grid word w (0..7) of a sub-block: group w / 2's 7 bits with their parity as bit 7
// (unpack_ksigns), bits 4 (w & 1) .. 4 (w & 1) + 3
__device__ __forceinline__ uint32_t gm_sign_nib(uint32_t aux, int w) {
    const uint32_t v = (aux >> (7 * (w >> 1))) & 127u;
    const uint32_t s = v ^ ((__popc(v) & 1u) << 7);
    return (s >> (4 * (w & 1))) & 15u;
}
// a grid word with byte j negated where bit j of `nib` is set: (g ^ 0xff) + 1 per byte, no carry out of a byte as
// every grid value is >= 1 - the bytes __vsub4(g ^ m, m) gives
__device__ __forceinline__ uint32_t gm_signed(uint32_t g, uint32_t nib) {
    const uint32_t b = (nib * 0x204081u) & 0x01010101u;   // bit j of nib to bit 0 of byte j
    const uint32_t m = (b << 8) - b;                      // 0xff in those bytes
    return (g ^ m) + b;
}
// Row `bp` (an IQ3_XXS block in shared memory, 2-byte aligned), sub-block ib: grid words t and 4 + t (values
// 4t..4t+3 and 16+4t..16+4t+3, the A fragment's), the 4-bit scale and the block scale
__device__ __forceinline__ void gm_decode(const uint8_t* bp, int ib, int t, const uint32_t* grid, uint32_t& lo,
                                          uint32_t& hi, int& ls, float& dw) {
    const uint16_t* a16 = (const uint16_t*) (bp + 66 + 4 * ib);
    const uint32_t aux = (uint32_t) a16[0] | ((uint32_t) a16[1] << 16);
    lo = gm_signed(grid[bp[2 + 8 * ib + t]], gm_sign_nib(aux, t));
    hi = gm_signed(grid[bp[6 + 8 * ib + t]], gm_sign_nib(aux, 4 + t));
    ls = (int) (aux >> 28);
    dw = __half2float(*(const __half*) bp);
}
#endif

constexpr int kM3ColWords = 148;
template<int TY, int MT, int NT, bool FAST_CP16 = false> struct M3Cfg {
    using Block = std::conditional_t<TY == 21, block_iq3_s, std::conditional_t<TY == 18, block_iq3_xxs,
                  std::conditional_t<TY == 23, block_iq4_xs,
                  std::conditional_t<TY == 14, block_q6_K,
                  std::conditional_t<TY == 17, block_iq2_xs,
                  std::conditional_t<TY == 22, block_iq2_s,
                  std::conditional_t<TY == 12, block_q4_K, block_q5_K>>>>>>>;
    static constexpr int R = 16 * MT;
    static constexpr int SEG = 2 * sizeof(Block);
    static constexpr int COLS = NT * kGmCols;
    // IQ2_XS keeps the standalone's 3 stages at the 32x16 tile (the grid-LUT decode regressed at 2);
    // IQ2_S's 1024-entry uint64 grid leaves room for only 2.
    static constexpr int STAGES = (MT == 2 && NT == 2) ? (TY == 17 ? 3 : 2) : (TY == 21 && MT == 1 && NT == 1 ? 5 : 3);
    static constexpr int PITCH = FAST_CP16 && (TY == 18 || TY == 21 || TY == 17 || TY == 22)
                                     ? ((SEG + 12 + 15) / 16) * 16
                                     : SEG;
    static constexpr int WBYTES = R * PITCH;
    static constexpr int SLOT = WBYTES + COLS * kM3ColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int GRID = TY == 21 ? 512 : TY == 18 ? 256 : TY == 17 ? 512 : TY == 22 ? 1024 : 0;
    static constexpr int GRID64 = TY == 17 || TY == 22 ? 1 : 0;   // the IQ2 grids are uint64_t
    static constexpr int SMEM = RING + GRID * (GRID64 ? 8 : 4);
    static_assert(!FAST_CP16 || (MT == 2 && NT == 2));
    static_assert(SMEM <= 48 * 1024 && SLOT % 16 == 0 && WBYTES % 16 == 0);
    static_assert(COLS * R * 9 * 4 <= RING);
};
static_assert(sizeof(block_iq3_s) == 110 && sizeof(block_q8_1) == 36);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gm_cp16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src) : "memory");
}
__device__ __forceinline__ void gm_cp16_z(void* dst, const void* src, int src_size) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(src_size) : "memory");
}
// Row `bp` (an IQ3_S block in shared memory, 2-byte aligned), sub-block ib: the signed grid words t and 4 + t (values
// 4t..4t+3 and 16+4t..16+4t+3, the A fragment's; sign bit v of the sub-block's 32 is value v's), the integer scale
// and the block scale
__device__ __forceinline__ void m3_decode(const uint8_t* bp, int ib, int t, const uint32_t* grid, uint32_t& lo,
                                          uint32_t& hi, int& ls, float& dw) {
    const uint32_t qh = bp[66 + ib];
    const uint16_t* s16 = (const uint16_t*) (bp + 74 + 4 * ib);
    const uint32_t sg = (uint32_t) s16[0] | ((uint32_t) s16[1] << 16);
    lo = gm_signed(grid[bp[2 + 8 * ib + t] | (((qh >> t) & 1u) << 8)], (sg >> (4 * t)) & 15u);
    hi = gm_signed(grid[bp[6 + 8 * ib + t] | (((qh >> (4 + t)) & 1u) << 8)], (sg >> (16 + 4 * t)) & 15u);
    ls = 1 + 2 * ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
    dw = __half2float(*(const __half*) bp);
}
template<int TY>
__device__ __forceinline__ void mk_decode(const uint8_t* bp, int w, int t, uint32_t& lo, uint32_t& hi,
                                          int& sc, float& d, float& dm) {
    using Block = typename M3Cfg<TY, 1, 1>::Block;
    const auto* b = reinterpret_cast<const Block*>(bp);
    const int shift = 4 * (w & 1);
    const uint8_t* qs = b->qs + 32 * (w / 2) + 4 * t;
    lo = (get_int_b4(qs, 0) >> shift) & 0x0f0f0f0f;
    hi = (get_int_b4(qs, 4) >> shift) & 0x0f0f0f0f;
    if constexpr (TY == 13) {
        lo |= ((get_int_b4(b->qh, t) >> w) & 0x01010101) << 4;
        hi |= ((get_int_b4(b->qh, 4 + t) >> w) & 0x01010101) << 4;
    }
    uint16_t aux[2];
    k_scale_min(b->scales, w & ~1, aux);
    sc = (aux[0] >> (8 * (w & 1))) & 63;
    d = __low2float(b->dm);
    dm = __high2float(b->dm) * ((aux[1] >> (8 * (w & 1))) & 63);
}

// Row `bp` (an IQ4_XS block in shared memory, 4-byte aligned), sub-block ib: the A fragment's 4 values
// 4t..4t+3 (low nibbles of qs[16*ib + 4t .. +3]) and 16+4t..16+4t+3 (high nibbles), plus the sub-block's
// 6-bit scale and the block scale.  The 4-bit quants map through the 16-entry kvalues_iq4nl codebook.
__device__ __forceinline__ void iq4xs_decode(const uint8_t* bp, int ib, int t, uint32_t& lo, uint32_t& hi,
                                             int& ls, float& dw) {
    const uint32_t w = *(const uint32_t*) (bp + 8 + 16 * ib + 4 * t);
    lo = 0;
    hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t byte = (w >> (8 * i)) & 0xFFu;
        lo |= (uint32_t) (uint8_t) kvalues_iq4nl[byte & 0xFu] << (8 * i);
        hi |= (uint32_t) (uint8_t) kvalues_iq4nl[byte >> 4] << (8 * i);
    }
    const uint16_t scales_h = *(const uint16_t*) (bp + 2);
    const uint8_t* scales_l = bp + 4;
    ls = (int) ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (int) (((scales_h >> (2 * ib)) & 3) << 4);
    dw = __half2float(*(const __half*) bp);
}

// d = A (16 x 16 s8, row) * B (16 x 8 s8, col), C = 0: the exact int32 dots for one 16-value half
__device__ __forceinline__ void gm_mma16(int (&d)[4], const uint32_t (&a)[2], uint32_t b) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b), "r"(0));
}
// Row `bp` (a Q6_K block in shared memory), sub-block w, 16-value half h: the A fragment's 8 values
// (one uint32 word: row g's half for h == 0, row g + 8's half for h == 1), the sub-block's signed int8
// scale and the block scale.  SEG / 2 = 210 is 2 mod 4, so the second block of a segment is only
// 2-byte aligned (aligned4 == (s == 0)); ql_base and qh_base are multiples of 4 either way.
__device__ __forceinline__ void q6k_decode(const uint8_t* bp, int w, int t, int h, bool aligned4, uint32_t& word,
                                           int& sc, float& dw) {
    const uint8_t* ql = bp;                    // 128 bytes: the low nibbles
    const uint8_t* qh = bp + 128;              // 64 bytes: the high 2 bits
    const int8_t* scales = (const int8_t*) (bp + 192);   // 16 signed scales
    const int p = w & 3, half128 = w >> 2;
    const int ql_base = half128 * 64 + (p & 1) * 32 + 16 * h + 4 * t;
    const int qh_base = half128 * 32 + 16 * h + 4 * t;
    uint32_t ql_word, qh_word;
    if (aligned4) {
        ql_word = *(const uint32_t*) (ql + ql_base);
        qh_word = *(const uint32_t*) (qh + qh_base);
    } else {
        ql_word = *(const uint16_t*) (ql + ql_base) | ((uint32_t) *(const uint16_t*) (ql + ql_base + 2) << 16);
        qh_word = *(const uint16_t*) (qh + qh_base) | ((uint32_t) *(const uint16_t*) (qh + qh_base + 2) << 16);
    }
    const uint32_t lo = (p & 2) ? (ql_word >> 4) & 0x0F0F0F0F : ql_word & 0x0F0F0F0F;
    const uint32_t hi5 = ((qh_word >> (2 * p)) & 0x03030303u) << 4;
    word = (lo | (hi5 & 0x10101010u)) + ((~hi5) & 0x20202020u) * 7u;
    sc = scales[half128 * 8 + 2 * p + h];
    dw = __half2float(*(const __half*) (bp + 208));
}

// The 4 values 16*half + 4t .. +3 of sub-block `ib` of the IQ2_XS block at `bp` (in shared
// memory), sign-negated per byte.  The word qs[2*ib + 2*half + t/2] holds the grid index in its
// low 9 bits and the sign bits in its high 7; the byte slice is at offset (t % 2) * 4 of the 8
// grid values.
__device__ __forceinline__ uint32_t iq2xs_decode4(const uint8_t* bp, int ib, int t, int half,
                                                  const uint64_t* grid) {
    const uint16_t* qs = (const uint16_t*) (bp + 2);
    const uint32_t q2l = qs[4 * ib + 2 * half + t / 2];
    const uint64_t gv = grid[q2l & 0x1FF];
    const uint32_t signs = unpack_ksigns((uint8_t) (q2l >> 9));
    const uint32_t sgn = __vcmpne4(signs & ((t & 1) ? 0x80402010u : 0x08040201u), 0);
    const uint32_t bytes = (uint32_t) (gv >> (8 * ((t & 1) * 4)));
    return __vsub4(bytes ^ sgn, sgn);   // per byte: negate where the sign bit is set
}
// The 4 values 16*half + 4t .. +3 of sub-block `ib` of the IQ2_S block at `bp` (in shared
// memory), sign-negated per byte: the 10-bit grid index is a byte of qs plus two bits of qh,
// the sign byte is in the second half of qs (Split<22>::load's layout).
__device__ __forceinline__ uint32_t iq2s_decode4(const uint8_t* bp, int ib, int t, int half,
                                                 const uint64_t* grid) {
    const int vg = half * 4 + t;                  // value-group 0..7
    const int l0 = 2 * (vg >> 1);                 // Split<22>::load's loop index
    const uint32_t qs_packed = get_int_b2(bp + 2, ib);
    const uint32_t qh = bp[66 + ib];
    const uint32_t signs_packed_32 = get_int_b2(bp + 2, 8 + ib);
    const uint32_t idx = packed_byte(qs_packed, l0 / 2) | ((qh << (8 - l0)) & 0x300);
    const uint32_t sgn = packed_byte(signs_packed_32, l0 / 2);
    const uint32_t gv = (uint32_t) (grid[idx] >> (32 * (vg & 1)));
    const uint32_t signs = (vg & 1)
        ? __vcmpne4(((sgn & 0x30) << 3) | ((sgn & 0xC0) << 17), 0)
        : __vcmpne4(((sgn & 0x03) << 7) | ((sgn & 0x0C) << 21), 0);
    return __vsub4(gv ^ signs, signs);   // per byte: negate where the sign bit is set
}
// Row `bp` (one of the two rows of the 16-row tile): the sub-block's two 16-value halves' A
// fragments a0/a1, the halves' 4-bit scales ls0/ls1 and the block scale dw.  The halves combine
// with SplitLs2::apply's arithmetic in the MMA loop.
template<int TY>
__device__ __forceinline__ void iq2_decode(const uint8_t* bp, int w, int t, const uint64_t* grid,
                                           uint32_t& a0, uint32_t& a1, int& ls0, int& ls1, float& dw) {
    dw = __half2float(*(const __half*) bp);
    const uint8_t sc = bp[(TY == 17 ? 66 : 74) + w];   // the scales trail the block
    ls0 = sc & 0x0F;
    ls1 = sc >> 4;
    if constexpr (TY == 17) {
        a0 = iq2xs_decode4(bp, w, t, 0, grid);
        a1 = iq2xs_decode4(bp, w, t, 1, grid);
    } else {
        a0 = iq2s_decode4(bp, w, t, 0, grid);
        a1 = iq2s_decode4(bp, w, t, 1, grid);
    }
}

template<int TY, int MT, int NT, bool FAST_CP16, int IIB>
__device__ __forceinline__ void m3_slot(float (&acc)[MT][NT][4][4], const uint8_t* slot,
                                        const void* s_grid, int w, int g, int t, int rb_mod16,
                                        int c_seg_mod16) {
    using C = M3Cfg<TY, MT, NT, FAST_CP16>;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const uint32_t* sx = reinterpret_cast<const uint32_t*>(slot + C::WBYTES) + 9 * (8 * s + w);
        // The activation fragment and the K-quant row sum depend only on the column, not on the row tile: load and
        // sum them once for all MT tiles (MT=2 would otherwise re-read shared memory and redo the reductions).
        uint32_t b0[NT], b1[NT];
        float d8a[NT], d8b[NT];
        int sx8v[NT][2];
#pragma unroll
        for (int ct = 0; ct < NT; ++ct) {
            const uint32_t* x = sx + ct * kGmCols * kM3ColWords;
            const uint32_t* xp = x + g * kM3ColWords;
            b0[ct] = xp[1 + t];
            b1[ct] = xp[5 + t];
            d8a[ct] = __low2float(*reinterpret_cast<const half2*>(x + (2 * t) * kM3ColWords));
            d8b[ct] = __low2float(*reinterpret_cast<const half2*>(x + (2 * t + 1) * kM3ColWords));
            if constexpr (TY == 12 || TY == 13) {
                // ds.y is the rounded pre-quantization sum. The scalar K-quants use sum(q8) * ds.x.
                int sum = ggml_cuda_dp4a(0x01010101, (int) b1[ct], ggml_cuda_dp4a(0x01010101, (int) b0[ct], 0));
                sum += __shfl_xor_sync(0xffffffff, sum, 1);
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                sx8v[ct][0] = __shfl_sync(0xffffffff, sum, 8 * t);
                sx8v[ct][1] = __shfl_sync(0xffffffff, sum, 8 * t + 4);
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            uint32_t a[4];
            int ls[2];
            float dw[2], dm[2];
            uint32_t a0[2], a1[2];   // TY == 14/17/22 only: the two 16-value halves' A fragments
            int sc0[2], sc1[2];      // TY == 14 only
            int ls0[2], ls1[2];      // TY == 17/22 only: the halves' 4-bit scales
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int rr = 16 * mt + 8 * h + g;
                int pad = 0;
                if constexpr (FAST_CP16) pad = (rr * rb_mod16 + c_seg_mod16) & 15;
                const uint8_t* bp = slot + rr * C::PITCH + pad + (C::SEG / 2) * s;
                if constexpr (TY == 21) m3_decode(bp, w, t, (const uint32_t*) s_grid, a[h], a[2 + h], ls[h], dw[h]);
                if constexpr (TY == 18) gm_decode(bp, w, t, (const uint32_t*) s_grid, a[h], a[2 + h], ls[h], dw[h]);
                if constexpr (TY == 23) iq4xs_decode(bp, w, t, a[h], a[2 + h], ls[h], dw[h]);
                if constexpr (TY == 12 || TY == 13) mk_decode<TY>(bp, w, t, a[h], a[2 + h], ls[h], dw[h], dm[h]);
                if constexpr (TY == 14) {
                    q6k_decode(bp, w, t, 0, s == 0, a0[h], sc0[h], dw[h]);
                    q6k_decode(bp, w, t, 1, s == 0, a1[h], sc1[h], dw[h]);
                }
                if constexpr (TY == 17 || TY == 22)
                    iq2_decode<TY>(bp, w, t, (const uint64_t*) s_grid, a0[h], a1[h], ls0[h], ls1[h], dw[h]);
            }
#pragma unroll
            for (int ct = 0; ct < NT; ++ct) {
                if constexpr (TY == 14) {
                    // two m16n8k16 MMAs (one per 16-value half), each with its own signed int8 scale
                    int si0[4], si1[4];
                    gm_mma16(si0, a0, b0[ct]);
                    gm_mma16(si1, a1, b1[ct]);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int si = sc0[q >> 1] * si0[q] + sc1[q >> 1] * si1[q];
                        const float d8 = (q & 1) ? d8b[ct] : d8a[ct];
                        acc[mt][ct][IIB + s][q] += dw[q >> 1] * d8 * (float) si;
                    }
                    continue;
                }
                if constexpr (TY == 17 || TY == 22) {
                    // two m16n8k16 MMAs (one per 16-value half), combined with SplitLs2::apply's
                    // arithmetic before the float accumulation
                    int si0[4], si1[4];
                    gm_mma16(si0, a0, b0[ct]);
                    gm_mma16(si1, a1, b1[ct]);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int sumi = (si0[q] * ls0[q >> 1] + si1[q] * ls1[q >> 1] + (si0[q] + si1[q]) / 2) / 4;
                        const float d = dw[q >> 1] * ((q & 1) ? d8b[ct] : d8a[ct]);
                        acc[mt][ct][IIB + s][q] += d * sumi;
                    }
                    continue;
                }
                int si[4];
                gm_mma(si, a, b0[ct], b1[ct]);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int h = q >> 1;
                    const float dx = (q & 1) ? d8b[ct] : d8a[ct];
                    if constexpr (TY == 23) si[q] *= (ls[h] - 32);
                    else if constexpr (TY == 18) si[q] = (ls[h] * si[q] + si[q] / 2) / 2;
                    else si[q] *= ls[h];
                    if constexpr (TY == 12 || TY == 13) {
                        acc[mt][ct][IIB + s][q] += dw[h] * (dx * si[q]) - dm[h] * (dx * sx8v[ct][q & 1]);
                    } else {
                        acc[mt][ct][IIB + s][q] += (dw[h] * dx) * si[q];
                    }
                }
            }
        }
    }
}
#endif

template<int TY, int MT, int NT, bool FAST_CP16 = false>
__global__ void __launch_bounds__(256, 2) mmvq_mma_kernel(const uint8_t* __restrict__ W, size_t rb,
                                                               const block_q8_1* __restrict__ X, float* __restrict__ y,
                                                               int n_in, int n_out, int ncols, int ld_y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = M3Cfg<TY, MT, NT, FAST_CP16>;
    __shared__ __align__(16) uint8_t s_m3[C::SMEM];
    void* s_grid = s_m3 + C::RING;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    if constexpr (TY == 21)
        for (int i = tid; i < C::GRID; i += 256) ((uint32_t*) s_grid)[i] = iq3s_grid[i];
    if constexpr (TY == 18) ((uint32_t*) s_grid)[tid] = iq3xxs_grid[tid];
    if constexpr (TY == 17)
        for (int i = tid; i < C::GRID; i += 256) ((uint64_t*) s_grid)[i] = iq2xs_grid[i];
    if constexpr (TY == 22)
        for (int i = tid; i < C::GRID; i += 256) ((uint64_t*) s_grid)[i] = iq2s_grid[i];
    const int row0 = blockIdx.x * C::R;
    const int nch = n_in / 512;
    const int last = n_out - 1;   // rows past n_out stage a valid row, never stored
    const uint8_t* xb = (const uint8_t*) X;
    const size_t col_bytes = (size_t) (n_in / 32) * 36;
    const bool w4 = (((size_t) W | rb) & 3) == 0;   // every row 4-byte aligned (rb is a multiple of 4 here)
    const bool x16 = ((size_t) xb & 15) == 0;      // then so is every run of 16 q8_1 blocks
    auto issue_w = [&](int c) {
        uint8_t* d = s_m3 + (c % C::STAGES) * C::SLOT;
        const uint8_t* src = W + (size_t) c * C::SEG;
        if constexpr (FAST_CP16) {
            if constexpr (TY == 18 || TY == 21 || TY == 17 || TY == 22) {
                const int i = tid & 15;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int rr = (tid >> 4) + 16 * mt;
                    const int pad = (rr * (int) rb + c * C::SEG) & 15;
                    const int left = pad + C::SEG - 16 * i;
                    if (left > 0) {
                        const uint8_t* s = W + (size_t) (row0 + rr) * rb + (size_t) c * C::SEG - pad + 16 * i;
                        gm_cp16_z(d + rr * C::PITCH + 16 * i, s, min(16, left));
                    }
                }
            } else {
                for (int q = tid; q < C::R * (C::SEG / 16); q += 256) {
                    const int rr = q / (C::SEG / 16), wq = q - rr * (C::SEG / 16);
                    gm_cp16(d + rr * C::PITCH + 16 * wq,
                            src + (size_t) min(row0 + rr, last) * rb + 16 * wq);
                }
            }
        } else if (w4) {
            for (int q = tid; q < C::R * (C::SEG / 4); q += 256) {
                const int rr = q / (C::SEG / 4), wq = q - rr * (C::SEG / 4);
                gm_cp4(d + rr * C::SEG + 4 * wq, src + (size_t) min(row0 + rr, last) * rb + 4 * wq);
            }
        } else {
            for (int q = tid; q < C::R * (C::SEG / 2); q += 256) {
                const int rr = q / (C::SEG / 2), wq = q - rr * (C::SEG / 2);
                *(uint16_t*) (d + rr * C::SEG + 2 * wq) =
                    *(const uint16_t*) (src + (size_t) min(row0 + rr, last) * rb + 2 * wq);
            }
        }
    };
    auto issue_x = [&](int c) {
        uint8_t* d = s_m3 + (c % C::STAGES) * C::SLOT + C::WBYTES;
        const uint8_t* src = xb + (size_t) c * 576;
        if (x16) {
            for (int q = tid; q < C::COLS * 36; q += 256) {
                const int cc = q / 36, wq = q - cc * 36;
                auto* dst = d + cc * (kM3ColWords * 4) + 16 * wq;
                if (cc < ncols) gm_cp16(dst, src + cc * col_bytes + 16 * wq);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        } else {
            for (int q = tid; q < C::COLS * 144; q += 256) {
                const int cc = q / 144, wq = q - cc * 144;
                auto* dst = d + cc * (kM3ColWords * 4) + 4 * wq;
                if (cc < ncols) gm_cp4(dst, src + cc * col_bytes + 4 * wq);
                else *reinterpret_cast<uint32_t*>(dst) = 0;
            }
        }
    };
    // weights (constant) before pdl_wait, activations after it; group 0 holds all of the first weights
#pragma unroll
    for (int c = 0; c < C::STAGES - 1; ++c)
        if (c < nch) issue_w(c);
    pdl_wait();
#pragma unroll
    for (int c = 0; c < C::STAGES - 1; ++c) {
        if (c < nch) issue_x(c);
        gm_commit();
    }
    float acc[MT][NT][4][4]{};
    const int rb_mod16 = (int) rb & 15;
    for (int c = 0; c < nch; ++c) {
        gm_wait<C::STAGES - 2>();   // slot c is here (this thread's copies) ...
        __syncthreads();            // ... and everyone's; slot (c - 1) % STAGES is free again
        if (c + C::STAGES - 1 < nch) {
            issue_w(c + C::STAGES - 1);
            issue_x(c + C::STAGES - 1);
        }
        gm_commit();
        const uint8_t* slot = s_m3 + (c % C::STAGES) * C::SLOT;
        const int c_seg_mod16 = (c * C::SEG) & 15;
        if (c & 1) m3_slot<TY, MT, NT, FAST_CP16, 2>(acc, slot, s_grid, w, g, t, rb_mod16, c_seg_mod16);
        else m3_slot<TY, MT, NT, FAST_CP16, 0>(acc, slot, s_grid, w, g, t, rb_mod16, c_seg_mod16);
    }
    gm_wait<0>();
    __syncthreads();
    float* s_part = (float*) s_m3;   // [column][row][9]: warp w's sum at w
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int ct = 0; ct < NT; ++ct)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int row = 16 * mt + 8 * (q >> 1) + g, col = 8 * ct + 2 * t + (q & 1);
                const float lo = acc[mt][ct][0][q] + acc[mt][ct][2][q];
                const float hi = acc[mt][ct][1][q] + acc[mt][ct][3][q];
                s_part[(col * C::R + row) * 9 + w] = lo + hi;
            }
    __syncthreads();
    for (int i = tid; i < C::R * ncols; i += 256) {
        const int row = i % C::R, col = i / C::R;
        if (row0 + row < n_out) {
            const float* p = s_part + (col * C::R + row) * 9;
            const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
            const float d0 = c0 + c2, d1 = c1 + c3;
            y[(size_t) col * ld_y + row0 + row] = d0 + d1;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();   // the host launches it only where device code for the tensor-core instructions was built
#endif
}

}  // namespace
}  // namespace basalt::kernels
