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
                  std::conditional_t<TY == 12, block_q4_K,
                  std::conditional_t<TY == 8, block_q8_0,
                  std::conditional_t<TY == 6, block_q5_0,
                  std::conditional_t<TY == 7, block_q5_1,
                  std::conditional_t<TY == 20, block_iq4_nl,
                  std::conditional_t<TY == 39, block_mxfp4,
                  std::conditional_t<TY == 42, block_q2_0,
                  std::conditional_t<TY == 16, block_iq2_xxs,
                  std::conditional_t<TY == 19, block_iq1_s,
                  std::conditional_t<TY == 29, block_iq1_m,
                  std::conditional_t<TY == 10, block_q2_K,
                  std::conditional_t<TY == 11, block_q3_K,
                  std::conditional_t<TY == 40, block_nvfp4, block_q5_K>>>>>>>>>>>>>>>>>>>;
    // values per block; a chunk is 512 values, so SEG holds 512 / QK blocks
    static constexpr int QK = (TY == 8 || TY == 6 || TY == 7 || TY == 20 || TY == 39) ? 32
                            : (TY == 42 || TY == 40) ? 64 : 256;   // 16, 19, 29, 10, 11 are all QK=256
    static constexpr int R = 16 * MT;
    static constexpr int SEG = (512 / QK) * sizeof(Block);
    static constexpr int COLS = NT * kGmCols;
    // IQ2_XS keeps the standalone's 3 stages at the 32x16 tile (the grid-LUT decode regressed at 2);
    // IQ2_S's 1024-entry uint64 grid leaves room for only 2.  qk=32 blocks stage 16 blocks per row, so the
    // NT=2 tile needs only 2 stages to fit the 48 KiB shared-memory cap.
    static constexpr int STAGES = (MT == 2 && NT == 2) ? (TY == 17 ? 3 : 2)
                            : (NT == 2 && QK == 32) ? 2
                            : (TY == 21 && MT == 1 && NT == 1 ? 5 : 3);
    static constexpr int PITCH = FAST_CP16 && (TY == 18 || TY == 21 || TY == 17 || TY == 22)
                                     ? ((SEG + 12 + 15) / 16) * 16
                                     : SEG;
    static constexpr int WBYTES = R * PITCH;
    static constexpr int SLOT = WBYTES + COLS * kM3ColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int GRID = TY == 21 ? 512 : TY == 18 ? 256 : TY == 17 ? 512 : TY == 22 ? 1024
                            : TY == 16 ? 256 : TY == 19 || TY == 29 ? 2048 : 0;
    static constexpr int GRID64 = TY == 17 || TY == 22 || TY == 16 ? 1 : 0;   // the IQ2 grids are uint64_t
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
// Row `bp` (the start of segment s's QK=32 blocks), block w: the A fragment's 4 values 4t..4t+3 (low nibbles of
// qs[4t..4t+3]) and 16+4t..16+4t+3 (high nibbles), plus the 5th bits from qh.  Codes are 5-bit, value = d * (code - 16).
__device__ __forceinline__ void q5_decode(const uint8_t* bp, int w, int t, uint32_t& lo, uint32_t& hi, int& ls,
                                          float& dw) {
    const uint8_t* b = bp + w * sizeof(block_q5_0);
    const int vl = get_int_b2(b + 6, t);          // qs is at offset 6 (d, then qh)
    const int vh = get_int_b2(b + 2, 0) >> (4 * t);   // qh is at offset 2
    uint32_t lo4 = (vl >> 0) & 0x0F0F0F0F;
    lo4 |= (vh << 4) & 0x00000010;
    lo4 |= (vh << 11) & 0x00001000;
    lo4 |= (vh << 18) & 0x00100000;
    lo4 |= (vh << 25) & 0x10000000;
    uint32_t hi4 = (vl >> 4) & 0x0F0F0F0F;
    hi4 |= (vh >> 12) & 0x00000010;
    hi4 |= (vh >> 5) & 0x00001000;
    hi4 |= (vh << 2) & 0x00100000;
    hi4 |= (vh << 9) & 0x10000000;
    lo = __vsubss4(lo4, 0x10101010u);   // value = d * (code - 16), per byte: a word subtract borrows across bytes
    hi = __vsubss4(hi4, 0x10101010u);
    ls = 1;
    dw = __half2float(*(const __half*) b);
}
// Row `bp` (the start of segment s's QK=32 blocks), block w: the A fragment's 4 values 4t..4t+3 (low nibbles of
// qs[4t..4t+3]) and 16+4t..16+4t+3 (high nibbles), plus the 5th bits from qh.  Codes are 5-bit, value = code * dm.x + dm.y.
__device__ __forceinline__ void q5_1_decode(const uint8_t* bp, int w, int t, uint32_t& lo, uint32_t& hi, int& ls,
                                            float& dw, float& dm) {
    const uint8_t* b = bp + w * sizeof(block_q5_1);
    const int vl = get_int_b2(b + 8, t);          // qs is at offset 8 (dm, then qh)
    const int vh = get_int_b2(b + 4, 0) >> (4 * t);   // qh is at offset 4
    uint32_t lo4 = (vl >> 0) & 0x0F0F0F0F;
    lo4 |= (vh << 4) & 0x00000010;
    lo4 |= (vh << 11) & 0x00001000;
    lo4 |= (vh << 18) & 0x00100000;
    lo4 |= (vh << 25) & 0x10000000;
    uint32_t hi4 = (vl >> 4) & 0x0F0F0F0F;
    hi4 |= (vh >> 12) & 0x00000010;
    hi4 |= (vh >> 5) & 0x00001000;
    hi4 |= (vh << 2) & 0x00100000;
    hi4 |= (vh << 9) & 0x10000000;
    lo = lo4;
    hi = hi4;
    ls = 1;
    const float2 dmf = __half22float2(*(const __half2*) b);
    dw = dmf.x;
    dm = dmf.y;
}
// Row `bp` (the start of segment s's QK=32 blocks), block w: the A fragment's 4 int8 values 4t..4t+3 and
// 16+4t..16+4t+3 of the Q8_0 block, plus the block scale.  qs is at offset 2 (d first).
__device__ __forceinline__ void q8_decode(const uint8_t* bp, int w, int t, uint32_t& lo, uint32_t& hi, int& ls,
                                          float& dw) {
    const uint8_t* b = bp + w * sizeof(block_q8_0);
    lo = *(const uint16_t*) (b + 2 + 4 * t) | ((uint32_t) *(const uint16_t*) (b + 2 + 4 * t + 2) << 16);
    hi = *(const uint16_t*) (b + 2 + 16 + 4 * t) | ((uint32_t) *(const uint16_t*) (b + 2 + 16 + 4 * t + 2) << 16);
    ls = 1;
    dw = __half2float(*(const __half*) b);
}
// Row `bp` (the start of segment s's QK=32 blocks), block w: the A fragment's 4 values 4t..4t+3 (low nibbles of
// qs[4t..4t+3]) and 16+4t..16+4t+3 (high nibbles), mapped through the 16-entry kvalues_iq4nl codebook.  qs is at
// offset 2 (d first).
__device__ __forceinline__ void iq4nl_decode(const uint8_t* bp, int w, int t, uint32_t& lo, uint32_t& hi, int& ls,
                                             float& dw) {
    const uint32_t word = *(const uint16_t*) (bp + w * sizeof(block_iq4_nl) + 2 + 4 * t)
        | ((uint32_t) *(const uint16_t*) (bp + w * sizeof(block_iq4_nl) + 2 + 4 * t + 2) << 16);
    lo = 0;
    hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t byte = (word >> (8 * i)) & 0xFFu;
        lo |= (uint32_t) (uint8_t) kvalues_iq4nl[byte & 0xFu] << (8 * i);
        hi |= (uint32_t) (uint8_t) kvalues_iq4nl[byte >> 4] << (8 * i);
    }
    ls = 1;
    dw = __half2float(*(const __half*) (bp + w * sizeof(block_iq4_nl)));
}
// Row `bp` (the start of segment s's QK=32 blocks), block w: the A fragment's 4 values 4t..4t+3 (low nibbles of
// qs[4t..4t+3]) and 16+4t..16+4t+3 (high nibbles), mapped through the 16-entry kvalues_mxfp4 codebook.  The block
// is 17 bytes (e, then qs), so the word is read as two uint16s.
__device__ __forceinline__ void mxfp4_decode(const uint8_t* bp, int w, int t, uint32_t& lo, uint32_t& hi, int& ls,
                                             float& dw) {
    const uint8_t* b = bp + w * sizeof(block_mxfp4);   // 17 bytes: odd, so byte loads (a uint16_t at b + 1 + 4t misaligns)
    const uint32_t word = (uint32_t) b[1 + 4 * t] | ((uint32_t) b[2 + 4 * t] << 8) | ((uint32_t) b[3 + 4 * t] << 16)
        | ((uint32_t) b[4 + 4 * t] << 24);
    lo = 0;
    hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t byte = (word >> (8 * i)) & 0xFFu;
        lo |= (uint32_t) (uint8_t) kvalues_mxfp4[byte & 0xFu] << (8 * i);
        hi |= (uint32_t) (uint8_t) kvalues_mxfp4[byte >> 4] << (8 * i);
    }
    ls = 1;
    dw = mxfp4_scale(b[0]);
}
// Row `bp` (the start of segment s's QK=64 blocks), block w / 2, half w % 2: the A fragment's 4 values 4t..4t+3
// and 16+4t..16+4t+3 of the 32-value half.  Each qs byte holds 4 2-bit values.  qs is at offset 2 (d first).
__device__ __forceinline__ void q2_decode(const uint8_t* bp, int w, int t, uint32_t& lo, uint32_t& hi, int& ls,
                                          float& dw) {
    // block w / 2, half w % 2: the half's 32 values are in qs bytes 8 * (w & 1) .. +7; value 4t + k is in byte t,
    // value 16 + 4t + k in byte 4 + t, each at bit 2 * k
    const uint8_t* b = bp + (w / 2) * sizeof(block_q2_0);
    const uint8_t* q = b + 2 + 8 * (w & 1);
    const uint32_t lo_b = q[t], hi_b = q[4 + t];
    lo = (lo_b & 3u) | ((lo_b >> 2) & 3u) << 8 | ((lo_b >> 4) & 3u) << 16 | ((lo_b >> 6) & 3u) << 24;
    hi = (hi_b & 3u) | ((hi_b >> 2) & 3u) << 8 | ((hi_b >> 4) & 3u) << 16 | ((hi_b >> 6) & 3u) << 24;
    lo = __vsubss4(lo, 0x01010101u);   // dq_q2_0: d * (code - 1), per byte: a word subtract borrows across bytes
    hi = __vsubss4(hi, 0x01010101u);
    ls = 1;
    dw = __half2float(*(const __half*) b);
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
// Fold an IQ1 grid value g in 0..15 with delta -1 +/- 0.125 into the int8 code 8 * (g - 1) +/- 1, the 0.125
// absorbed into dw: exact in int32, so no activation row sums are needed for the delta term.  Packed-byte
// form: 15 << 3 = 120 < 256, so the shift never carries between bytes, and __vsub4 subtracts per byte
// (it splits b into bytes too, so the constants are byte-replicated).
__device__ __forceinline__ uint32_t iq1_fold(uint32_t g, bool neg) {
    uint32_t c = (g & 0x0f0f0f0f) << 3;   // 8 * nibble per byte, no cross-byte carry
    c = __vsub4(c, 0x08080808u);           // 8 * (nibble - 1) per byte
    return __vsub4(c, neg ? 0x01010101u : 0xffffffffu);   // +/- 1 per byte (0xff subtracts as +1)
}
// Row `bp` (an IQ2_XXS block in shared memory), sub-block w: the A fragment's 4 values 4t..4t+3 (group t) and
// 16+4t..16+4t+3 (group 4 + t), the 5-bit scale and the block scale.  The grid index is a byte of the q2 word,
// the sign bits a 7-bit pack of the aux word (Split<16>::load's layout; the aux word is the next sub-block's q2).
__device__ __forceinline__ void iq2xxs_decode(const uint8_t* bp, int w, int t, const uint64_t* grid, uint32_t& lo,
                                              uint32_t& hi, int& ls, float& dw) {
    const uint16_t* qs = (const uint16_t*) (bp + 2);
    // Fmt<16> steps iqs by 2: sub-block w's q2 is word 2*w, its aux32 word 2*w + 1
    const uint32_t q2 = get_int_b2(qs, 2 * w);
    const uint32_t aux32 = get_int_b2(qs, 2 * w + 1);
    ls = (int) ((aux32 >> 27) | 1u);
    dw = __half2float(*(const __half*) bp);
    const int b0 = t >> 1, b1 = 2 + (t >> 1);
    const uint2 gp0 = ((const uint2*) grid)[packed_byte(q2, b0)];
    const uint2 gp1 = ((const uint2*) grid)[packed_byte(q2, b1)];
    const uint32_t s0 = unpack_ksigns(aux32 >> (7 * b0));
    const uint32_t s1 = unpack_ksigns(aux32 >> (7 * b1));
    if ((t & 1) == 0) {
        const uint32_t sg0 = __vcmpne4(s0 & 0x08040201u, 0);
        lo = __vsub4(gp0.x ^ sg0, sg0);
        const uint32_t sg1 = __vcmpne4(s1 & 0x08040201u, 0);
        hi = __vsub4(gp1.x ^ sg1, sg1);
    } else {
        const uint32_t sg0 = __vcmpne4(s0 & 0x80402010u, 0);
        lo = __vsub4(gp0.y ^ sg0, sg0);
        const uint32_t sg1 = __vcmpne4(s1 & 0x80402010u, 0);
        hi = __vsub4(gp1.y ^ sg1, sg1);
    }
}
// Row `bp` (an IQ1_S block in shared memory), sub-block w: the A fragment's 4 values 4t..4t+3 (group t) and
// 16+4t..16+4t+3 (group 4 + t), the 4-bit scale and the block scale (x 0.125, the delta folded into the codes).
__device__ __forceinline__ void iq1s_decode(const uint8_t* bp, int w, int t, const uint32_t* grid, uint32_t& lo,
                                            uint32_t& hi, int& ls, float& dw) {
    const uint32_t qs_packed = get_int_b2(bp + 2, w);
    const uint16_t qh = *(const uint16_t*) (bp + 34 + 2 * w);
    ls = (int) (((qh >> 11) & 0x0E) + 1);
    dw = __half2float(*(const __half*) bp) * 0.125f;
    const int idx_lo = packed_byte(qs_packed, t / 2) | (((qh >> 3 * (t / 2)) & 0x07) << 8);
    const int idx_hi = packed_byte(qs_packed, (4 + t) / 2) | (((qh >> 3 * ((4 + t) / 2)) & 0x07) << 8);
    const uint32_t glo = grid[idx_lo], ghi = grid[idx_hi];
    const uint32_t g_lo = (t & 1) ? (glo >> 4) & 0x0F0F0F0F : glo & 0x0F0F0F0F;
    const uint32_t g_hi = ((4 + t) & 1) ? (ghi >> 4) & 0x0F0F0F0F : ghi & 0x0F0F0F0F;
    lo = iq1_fold(g_lo, (qh & 0x8000) != 0);
    hi = iq1_fold(g_hi, (qh & 0x8000) != 0);
}
// Row `bp` (an IQ1_M block in shared memory), sub-block w: the two 16-value halves' A fragments (groups t and
// 4 + t), the halves' 3-bit scales folded into dw_lo / dw_hi (x 0.125, the deltas folded into the codes).
__device__ __forceinline__ void iq1m_decode(const uint8_t* bp, int w, int t, const uint32_t* grid, uint32_t& a0,
                                            uint32_t& a1, float& dw_lo, float& dw_hi) {
    const uint32_t qs_packed = get_int_b4(bp, w);
    const uint16_t* sc = (const uint16_t*) (bp + 48);
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float dw = __half2float(scale.f16);
    const int tmp = sc[w / 2] >> (6 * (w % 2));
    dw_lo = dw * 0.125f * (float) (2 * ((tmp >> 0) & 0x07) + 1);
    dw_hi = dw * 0.125f * (float) (2 * ((tmp >> 3) & 0x07) + 1);
    auto group = [&](int g) -> uint32_t {
        const int l0 = g & ~1;
        const int qhl = bp[32 + 2 * w + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const uint32_t gv = grid[packed_byte(qs_packed, l0 / 2) | ((qhl & 0x07) << 8)];
        const uint32_t gval = (g & 1) ? (gv >> 4) & 0x0F0F0F0F : gv & 0x0F0F0F0F;
        return iq1_fold(gval, (qhl & 0x08) != 0);
    };
    a0 = group(t);
    a1 = group(4 + t);
}
// The 4 values 4t..4t+3 (word t) and 16+4t..16+4t+3 (word 4 + t) of the Q2_K block at `bp` for the mma's
// window w: sub-blocks 8*(w/4) + t and 8*(w/4) + 4 + t, group w % 4 each (q2_K_dot's strided layout).  The
// scale folds into the codes (sc * q <= 45, fits int8); the mins are returned for the min A fragment.
__device__ __forceinline__ void q2k_decode(const uint8_t* bp, int w, int t, uint32_t& lo, uint32_t& hi, int& mlo,
                                           int& mhi, float& dw, float& dm) {
    const block_q2_K* b = reinterpret_cast<const block_q2_K*>(bp);
    const int i = w & 3;
    auto group = [&](int iqs, uint32_t& a, int& m) {
        const uint32_t v = get_int_b4(b->qs, iqs);
        const int off = (iqs & ~7) + ((iqs & 7) >> 2);
        const uint8_t sb = b->scales[off + 2 * i];
        const uint32_t q = (v >> (2 * i)) & 0x03030303u;
        a = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {   // per byte: q * scale (fits int8, max 45)
            a |= (uint32_t) (uint8_t) ((int) ((q >> (8 * j)) & 0x03) * (sb & 0x0F)) << (8 * j);
        }
        m = sb >> 4;
    };
    group(8 * (w >> 2) + t, lo, mlo);
    group(8 * (w >> 2) + 4 + t, hi, mhi);
    const float2 dmf = __half22float2(b->dm);
    dw = dmf.x;
    dm = dmf.y;
}
// The 4 values 4t..4t+3 (word t) and 16+4t..16+4t+3 (word 4 + t) of the Q3_K block at `bp` for the mma's
// window w: sub-blocks 8*(w/4) + t and 8*(w/4) + 4 + t, group w % 4 each (q3_K_dot's strided layout).  The
// signed 6-bit scales are per word, so the codes are folded as (sc + 1) * q (always fits int8: max 124,
// min -128) and the unscaled q is returned for the second mma, whose dot is subtracted back.
__device__ __forceinline__ void q3k_decode(const uint8_t* bp, int w, int t, uint32_t& lo, uint32_t& hi, uint32_t& qlo,
                                           uint32_t& qhi, float& dw) {
    const block_q3_K* b = reinterpret_cast<const block_q3_K*>(bp);
    const int i = w & 3;
    auto group = [&](int iqs, uint32_t& a, uint32_t& q) {
        const uint32_t vl = get_int_b2(b->qs, iqs);
        const uint32_t vh = (~get_int_b2(b->hmask, iqs % 8) >> (4 * (iqs / 8))) & 0x0F0F0F0F;
        const uint32_t vil = (vl >> (2 * i)) & 0x03030303u;
        const uint32_t vih = ((vh >> i) << 2) & 0x04040404u;
        q = __vsubss4(vil, vih);
        const int isc = ((iqs & ~7) + ((iqs & 7) >> 2)) + 2 * i;
        const int sc_low = (b->scales[isc % 8] >> (4 * (isc / 8))) & 0x0F;
        const int sc_high = ((b->scales[8 + isc % 4] >> (2 * (isc / 4))) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        a = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {   // per byte: (sc + 1) * q (fits int8)
            a |= (uint32_t) (uint8_t) ((sc + 1) * (int) (int8_t) ((q >> (8 * j)) & 0xFF)) << (8 * j);
        }
    };
    group(8 * (w >> 2) + t, lo, qlo);
    group(8 * (w >> 2) + 4 + t, hi, qhi);
    dw = __half2float(b->d);
}
// Half `half` (0 = K 0..15, 1 = K 16..31) of NVFP4 block w / 2: the A fragment's 4 values 4t..4t+3 (the
// sub-block's group t, E2M1 codes doubled in kvalues_fp4) and the sub-block's UE4M3 scale (halved).
__device__ __forceinline__ void nvfp4_decode(const uint8_t* bp, int w, int t, int half, uint32_t& a, float& dw) {
    const block_nvfp4* b = reinterpret_cast<const block_nvfp4*>(bp + (w / 2) * sizeof(block_nvfp4));
    const int iqs = 2 * (w & 1) + half;
    const int i = t & 1;   // v[i] is the word holding group t
    const int2 v = get_int_from_table_16(get_int_b4(b->qs, 2 * iqs + i), kvalues_fp4);
    a = (t & 2) ? v.y : v.x;
    dw = nvfp4_scale_dev(b->d[iqs]);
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
            if constexpr (TY == 12 || TY == 13 || TY == 7) {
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
            uint32_t a0[2], a1[2];   // TY == 14/17/22/29/10/11/40: the two 16-value halves' A fragments
            int sc0[2], sc1[2];      // TY == 14 only
            int ls0[2], ls1[2];      // TY == 17/22 only: the halves' 4-bit scales
            float dw_lo[2], dw_hi[2];   // TY == 29/40 only: the halves' scales folded into dw
            int mlo[2], mhi[2];         // TY == 10 only: the two halves' mins
            uint32_t aq[4];             // TY == 11 only: the unscaled q A fragment
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int rr = 16 * mt + 8 * h + g;
                int pad = 0;
                if constexpr (FAST_CP16) pad = (rr * rb_mod16 + c_seg_mod16) & 15;
                const uint8_t* bp = slot + rr * C::PITCH + pad + (C::SEG / 2) * s;
                if constexpr (TY == 21) {
                    m3_decode(bp, w, t, (const uint32_t*) s_grid, a[h], a[2 + h], ls[h], dw[h]);
                }
                if constexpr (TY == 18) gm_decode(bp, w, t, (const uint32_t*) s_grid, a[h], a[2 + h], ls[h], dw[h]);
                if constexpr (TY == 23) iq4xs_decode(bp, w, t, a[h], a[2 + h], ls[h], dw[h]);
                if constexpr (TY == 12 || TY == 13) mk_decode<TY>(bp, w, t, a[h], a[2 + h], ls[h], dw[h], dm[h]);
                if constexpr (TY == 6) q5_decode(bp, w, t, a[h], a[2 + h], ls[h], dw[h]);
                if constexpr (TY == 7) q5_1_decode(bp, w, t, a[h], a[2 + h], ls[h], dw[h], dm[h]);
                if constexpr (TY == 8) q8_decode(bp, w, t, a[h], a[2 + h], ls[h], dw[h]);
                if constexpr (TY == 20) iq4nl_decode(bp, w, t, a[h], a[2 + h], ls[h], dw[h]);
                if constexpr (TY == 39) mxfp4_decode(bp, w, t, a[h], a[2 + h], ls[h], dw[h]);
                if constexpr (TY == 42) q2_decode(bp, w, t, a[h], a[2 + h], ls[h], dw[h]);
                if constexpr (TY == 16) iq2xxs_decode(bp, w, t, (const uint64_t*) s_grid, a[h], a[2 + h], ls[h], dw[h]);
                if constexpr (TY == 19) iq1s_decode(bp, w, t, (const uint32_t*) s_grid, a[h], a[2 + h], ls[h], dw[h]);
                if constexpr (TY == 29) iq1m_decode(bp, w, t, (const uint32_t*) s_grid, a0[h], a1[h], dw_lo[h], dw_hi[h]);
                if constexpr (TY == 10) q2k_decode(bp, w, t, a0[h], a1[h], mlo[h], mhi[h], dw[h], dm[h]);
                if constexpr (TY == 11) q3k_decode(bp, w, t, a[h], a[2 + h], aq[h], aq[2 + h], dw[h]);
                if constexpr (TY == 40) {
                    nvfp4_decode(bp, w, t, 0, a0[h], dw_lo[h]);
                    nvfp4_decode(bp, w, t, 1, a1[h], dw_hi[h]);
                }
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
                if constexpr (TY == 29 || TY == 40) {
                    // two m16n8k16 MMAs (one per 16-value half), each half's scale folded into dw_lo / dw_hi
                    int si0[4], si1[4];
                    gm_mma16(si0, a0, b0[ct]);
                    gm_mma16(si1, a1, b1[ct]);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float d8 = (q & 1) ? d8b[ct] : d8a[ct];
                        acc[mt][ct][IIB + s][q] += d8 * (dw_lo[q >> 1] * (float) si0[q] + dw_hi[q >> 1] * (float) si1[q]);
                    }
                    continue;
                }
                if constexpr (TY == 10) {
                    // two m16n8k16 MMAs per half (scale-folded codes and min codes), q2_K_dot's arithmetic
                    int si0[4], si1[4], mi0[4], mi1[4];
                    gm_mma16(si0, a0, b0[ct]);
                    gm_mma16(si1, a1, b1[ct]);
                    uint32_t amin0[2], amin1[2];
                    amin0[0] = (uint32_t) mlo[0] * 0x01010101u; amin0[1] = (uint32_t) mlo[1] * 0x01010101u;
                    amin1[0] = (uint32_t) mhi[0] * 0x01010101u; amin1[1] = (uint32_t) mhi[1] * 0x01010101u;
                    gm_mma16(mi0, amin0, b0[ct]);
                    gm_mma16(mi1, amin1, b1[ct]);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float d8 = (q & 1) ? d8b[ct] : d8a[ct];
                        acc[mt][ct][IIB + s][q] += dw[q >> 1] * d8 * (float) (si0[q] + si1[q])
                            - dm[q >> 1] * d8 * (float) (mi0[q] + mi1[q]);
                    }
                    continue;
                }
                if constexpr (TY == 11) {
                    // two m16n8k32 MMAs: the (sc + 1) * q fold and the unscaled q, subtracted back
                    int si[4], qi[4];
                    gm_mma(si, a, b0[ct], b1[ct]);
                    gm_mma(qi, aq, b0[ct], b1[ct]);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float dx = (q & 1) ? d8b[ct] : d8a[ct];
                        acc[mt][ct][IIB + s][q] += dw[q >> 1] * dx * (float) (si[q] - qi[q]);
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
                    else if constexpr (TY == 16) si[q] = (si[q] * ls[h]) / 8;   // IQ2_XXS: sumi * ls / 8
                    else si[q] *= ls[h];
                    if constexpr (TY == 12 || TY == 13) {
                        acc[mt][ct][IIB + s][q] += dw[h] * (dx * si[q]) - dm[h] * (dx * sx8v[ct][q & 1]);
                    } else if constexpr (TY == 7) {
                        // Q5_1: code * dm.x + dm.y, the dm.y term against the activation row sum
                        acc[mt][ct][IIB + s][q] += dw[h] * (dx * si[q]) + dm[h] * (dx * sx8v[ct][q & 1]);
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
    if constexpr (TY == 16)
        for (int i = tid; i < C::GRID; i += 256) ((uint64_t*) s_grid)[i] = iq2xxs_grid[i];
    if constexpr (TY == 19 || TY == 29)
        for (int i = tid; i < C::GRID; i += 256) ((uint32_t*) s_grid)[i] = iq1s_grid_gpu[i];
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
