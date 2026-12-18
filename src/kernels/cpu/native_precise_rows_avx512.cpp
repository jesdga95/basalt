// src/kernels/cpu/native_precise_rows_avx512.cpp - the AVX-512 form of the pinned MXFP4 row products.
//
// The scalar file is the oracle.  This file keeps its arithmetic exactly: a group of 16 consecutive row_dot_multi
// calls is four VNNI partial sums (four products per call) followed by one rounded FMA per lane.  The 16 lanes are
// precisely the lanes 0..15 or 16..31 of the card's warp, alternating by group, so each lane sees its calls in the
// same order.  The final xor butterfly is the card's warp_sum.  Activations (and their per-call scales) are packed
// once per token into that call/chunk layout; weights are decoded once per row and shared by the token batch.
#include "basalt/kernels/cpu/native_precise_rows.hpp"
#include "basalt/kernels/native_precise.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cstdint>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

using namespace basalt::kernels;

constexpr int kMaxT = 4;
constexpr int kMaxN = 4096;
constexpr int kMaxBlocks = kMaxN / 32;    // 128 block_q8_0
constexpr int kMaxCalls = kMaxN / 16;     // two calls per block; also the per-call duplicated scale count

struct alignas(64) ActPack {
    // For each 16-call group: four chunks of 64 bytes.  A chunk has one dword per call, and a dword has the call's
    // four products for that chunk.  This is exactly the operand layout of four vpdpbusd instructions per token.
    uint8_t q[kMaxT][kMaxN];
    // The Q8_0 block scale per call, in the same call order as q (a block's scale duplicated over its two calls),
    // so the group's sixteen d scales load as one vector.
    float d[kMaxT][kMaxCalls];
};

ActPack* act_buf() {
    alignas(64) static thread_local ActPack buf;
    return &buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

// The signed MXFP4 codes, in ggml's pair layout: [even low nibbles | even high nibbles | odd low | odd high].
// Each 128-bit lane has the 16-byte table, so the byte shuffle is a table lookup for every nibble.
inline __m512i decode_pair(const block_mxfp4* x, const __m512i values, const __m256i m4b) {
    const __m128i q0 = _mm_loadu_si128((const __m128i*) x[0].qs);
    const __m128i q1 = _mm_loadu_si128((const __m128i*) x[1].qs);
    const __m256i q = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
    const __m256i lo = _mm256_and_si256(q, m4b);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
    const __m512i lh = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    const __m512i codes = _mm512_shuffle_i64x2(lh, lh, _MM_SHUFFLE(3, 1, 2, 0));
    return _mm512_shuffle_epi8(values, codes);
}

// For a pair, the four calls are even/low, even/high, odd/low, odd/high.  These are the source byte positions of
// each call's four products in the pair layout above.  The index vector for permutex2var takes 16 bytes from the
// first pair and 16 from the second; the upper half is overwritten when the two pair results are joined.
struct ChunkIndices {
    uint8_t v[4][64];
    constexpr ChunkIndices() : v{} {
        for (int g = 0; g < 4; ++g)
            for (int q = 0; q < 4; ++q) {
                const int base = (q < 2 ? 0 : 32) + (g >= 2 ? 16 : 0) + (q & 1) * 8 + (g & 1) * 4;
                for (int r = 0; r < 4; ++r) {
                    const int p = base + r;
                    v[g][q * 4 + r] = (uint8_t) p;
                    v[g][16 + q * 4 + r] = (uint8_t) (64 + p);
                }
            }
    }
};
constexpr ChunkIndices kChunkIndices{};

// Join four decoded pairs into one 16-call chunk.  The low 256 bits of each permutex2var result hold two pairs;
// the second result's low 256 bits become the upper 256 bits of the result.
inline __m512i make_chunk(const __m512i sw[4], int g) {
    const __m512i idx = _mm512_loadu_si512((const void*) kChunkIndices.v[g]);
    const __m512i p01 = _mm512_permutex2var_epi8(sw[0], idx, sw[1]);
    const __m512i p23 = _mm512_permutex2var_epi8(sw[2], idx, sw[3]);
    return _mm512_inserti64x4(p01, _mm512_castsi512_si256(p23), 1);
}

// The eight E8M0 scale bytes of a group's eight weight blocks sit at byte 0 of each 17-byte block.  They are at
// byte offsets 0,17,...,119 of the group; the two 64-byte loads below cover offsets 0..127, and these positions
// (0..51 in the low load, 4..55+64 in the high) land the eight e bytes in the result's low 8 bytes.  Every group's
// 128-byte window is inside the row (the last block of a group starts at most at byte 2040, row_bytes 2176).
alignas(16) constexpr uint8_t kEByteSel[16] = {0, 17, 34, 51, 64 + 4, 64 + 21, 64 + 38, 64 + 55,
                                               0, 0, 0, 0, 0, 0, 0, 0};

// mxfp4_scale's eight E8M0 bytes -> eight fp32, as the same bit pattern the scalar builds: 2^(e-128) for e >= 2,
// the two tiny exponents (0x00200000 << e) for e < 2.  Then each weight scale is duplicated over its two calls,
// matching the per-call q/d layout, to give the group's sixteen weight scales.
inline __m512 weight_scales16(const block_mxfp4* wb) {
    const __m512i lo = _mm512_loadu_si512((const void*) wb);
    const __m512i hi = _mm512_loadu_si512((const void*) ((const uint8_t*) wb + 64));
    const __m512i idx = _mm512_castsi128_si512(_mm_load_si128((const __m128i*) kEByteSel));
    const __m512i gathered = _mm512_permutex2var_epi8(lo, idx, hi);
    const __m128i e8 = _mm512_castsi512_si128(gathered);
    const __m256i e32 = _mm256_cvtepu8_epi32(e8);
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i normal = _mm256_slli_epi32(_mm256_sub_epi32(e32, one), 23);   // (e-1) << 23
    const __m256i eq0 = _mm256_cmpeq_epi32(e32, _mm256_setzero_si256());
    const __m256i eq1 = _mm256_cmpeq_epi32(e32, one);
    const __m256i tiny0 = _mm256_and_si256(eq0, _mm256_set1_epi32(0x00200000));  // e = 0
    const __m256i tiny1 = _mm256_and_si256(eq1, _mm256_set1_epi32(0x00400000));  // e = 1
    const __m256i small = _mm256_or_si256(tiny0, tiny1);
    const __m256i keep = _mm256_or_si256(eq0, eq1);
    const __m256i bits = _mm256_or_si256(_mm256_andnot_si256(keep, normal), small);
    const __m256 ws8 = _mm256_castsi256_ps(bits);
    // duplicate each of the eight into the pair of lanes of its block's two calls
    const __m512 ws8z = _mm512_insertf32x8(_mm512_castps256_ps512(ws8), ws8, 1);
    const __m512i dup = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    return _mm512_permutexvar_ps(dup, ws8z);
}

template<int NT>
void prep_tokens(const void* const* act, int n, ActPack* ap) {
    const int calls = n / 16;       // two calls per 32-value block; n is a multiple of 256
    const int nb = n / 32;
    for (int t = 0; t < NT; ++t) {
        const block_q8_0* y = (const block_q8_0*) act[t];
        for (int b = 0; b < nb; ++b) ap->d[t][2 * b] = ap->d[t][2 * b + 1] = h2f(y[b].d);
        for (int k = 0; k < calls; ++k) {
            const block_q8_0* ab = y + (k >> 1);
            const int h = k & 1, group = k / 16, c = k & 15;
            for (int g = 0; g < 4; ++g) {
                const int src = (g >= 2 ? 16 : 0) + 8 * h + 4 * (g & 1);
                std::memcpy(ap->q[t] + group * 256 + g * 64 + c * 4, ab->qs + src, 4);
            }
        }
    }
}

struct ButterflyIndices {
    int32_t v[4][16];
    constexpr ButterflyIndices() : v{} {
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 16; ++i) v[j][i] = i ^ (8 >> j);
    }
};
constexpr ButterflyIndices kButterflyIndices{};

inline __m512 butterfly16(__m512 x, int j) {
    const __m512i idx = _mm512_loadu_si512((const void*) kButterflyIndices.v[j]);
    return _mm512_add_ps(x, _mm512_permutexvar_ps(idx, x));
}

// One 16-call group's integer sums into s, which the caller holds in a register (an even group's lanes are the
// low half, an odd group's the high half).  `ws` is the group's sixteen weight scales, shared by every token.
template<int NT>
inline void accumulate_group(int group, const block_mxfp4* wb, const __m512i values,
                             const __m256i m4b, const __m512i zero, const __m512 ws, ActPack* ap,
                             __m512 (&s)[NT]) {
    __m512i sw[4];
#pragma GCC unroll 4
    for (int p = 0; p < 4; ++p) sw[p] = decode_pair(wb + 2 * p, values, m4b);

    // VNNI reads the first operand unsigned and the second signed, and the sign of the weight can never overflow
    // that way (the nibble values are +-7 at most), so the weights go in signed and the activations unsigned.  An
    // activation code of -128 would break negating it for a negative weight (-(-128) is not an int8), so the codes
    // ride in their +128-biased byte form (xor 0x80) and the products pick up 128 * sum(w) per call, which corr
    // subtracts back exactly - int32, far from any overflow, so the sum per call stays the scalar's exact sumi.
    __m512i acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = zero;
    __m512i corr = zero;
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i bias = _mm512_set1_epi8((char) 0x80);
    const uint8_t* qbase = ap->q[0] + group * 256;
    const size_t stride = sizeof(ap->q[0]);
#pragma GCC unroll 4
    for (int g = 0; g < 4; ++g) {
        const __m512i swg = make_chunk(sw, g);
        corr = _mm512_dpbusd_epi32(corr, ones, swg);
#pragma GCC unroll 4
        for (int t = 0; t < NT; ++t) {
            const __m512i a = _mm512_load_si512((const void*) (qbase + t * stride + g * 64));
            const __m512i ab = _mm512_xor_si512(a, bias);
            acc[t] = _mm512_dpbusd_epi32(acc[t], ab, swg);
        }
    }
    const __m512i corr128 = _mm512_slli_epi32(corr, 7);
#pragma GCC unroll 4
    for (int t = 0; t < NT; ++t) acc[t] = _mm512_sub_epi32(acc[t], corr128);
#pragma GCC unroll 4
    for (int t = 0; t < NT; ++t) {
        const __m512 das = _mm512_load_ps(ap->d[t] + group * 16);
        s[t] = _mm512_fmadd_ps(_mm512_mul_ps(ws, das), _mm512_cvtepi32_ps(acc[t]), s[t]);
    }
}

template<int NT>
void rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const int groups = n / 256;    // n is a multiple of 256, so two calls-per-block * 8 blocks = one group
    ActPack* ap = act_buf();
    prep_tokens<NT>(act, n, ap);
    const __m512i values = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_mxfp4));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m512i zero = _mm512_setzero_si512();

    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        __m512 slo[NT], shi[NT];
        for (int t = 0; t < NT; ++t) slo[t] = shi[t] = _mm512_setzero_ps();

        int group = 0;
        for (; group + 1 < groups; group += 2) {   // an even group feeds the low half, the next odd group the high
            const block_mxfp4* wb = (const block_mxfp4*) row + group * 8;
            accumulate_group<NT>(group, wb, values, m4b, zero, weight_scales16(wb), ap, slo);
            const block_mxfp4* wb1 = (const block_mxfp4*) row + (group + 1) * 8;
            accumulate_group<NT>(group + 1, wb1, values, m4b, zero, weight_scales16(wb1), ap, shi);
        }
        if (group < groups) {   // groups is odd (a 768-wide row has three): the last group is even
            const block_mxfp4* wb = (const block_mxfp4*) row + group * 8;
            accumulate_group<NT>(group, wb, values, m4b, zero, weight_scales16(wb), ap, slo);
        }

        for (int t = 0; t < NT; ++t) {
            // Offset 16 joins the two 16-lane halves.  Only lane 0 is stored by the card, so the later butterfly
            // steps need just this half; each step has the same per-lane operand order as __shfl_xor_sync.
            __m512 a = _mm512_add_ps(slo[t], shi[t]);
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) a = butterfly16(a, j);
            out[t][r] = _mm_cvtss_f32(_mm512_castps512_ps128(a));
        }
    }
}

inline __m512 abs_vec(__m512 x) {
    return _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), _mm512_set1_epi32(0x7fffffff)));
}

inline __m512 copy_sign_vec(__m512 magnitude, __m512 x) {
    __m512i m = _mm512_and_si512(_mm512_castps_si512(magnitude), _mm512_set1_epi32(0x7fffffff));
    const __m512i s = _mm512_and_si512(_mm512_castps_si512(x), _mm512_set1_epi32((int) 0x80000000u));
    return _mm512_castsi512_ps(_mm512_or_si512(m, s));
}

// One canonical Q8_0 block.  The scale is formed by the scalar pinned operations; only the order-free amax and the
// independent codes are vectorized.  Explicit round-to-nearest-even conversions do not depend on the MXCSR mode.
inline void quantize_block_avx512(const float* x, uint8_t* ob) {
    const __m512 x0 = _mm512_loadu_ps(x), x1 = _mm512_loadu_ps(x + 16);
    const __m512 zero = _mm512_setzero_ps();
    const __mmask16 nan0 = _mm512_cmp_ps_mask(x0, x0, _CMP_UNORD_Q);
    const __mmask16 nan1 = _mm512_cmp_ps_mask(x1, x1, _CMP_UNORD_Q);
    __m512 a0 = _mm512_mask_mov_ps(abs_vec(x0), nan0, zero);
    __m512 a1 = _mm512_mask_mov_ps(abs_vec(x1), nan1, zero);
    float amax;
    if (nan0 == 0xffff && nan1 == 0xffff) amax = detail::f32_from_bits(0x7fc00000u);
    else amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
    const float d = q8_1_finite(precise_div(amax, 127.0f));
    const float id = precise_div(1.0f, d);
    const uint16_t bits = f16_from_f32(d);
    std::memcpy(ob, &bits, sizeof(bits));

    const __m512 idv = _mm512_set1_ps(id);
    __m512 q0 = _mm512_mul_ps(x0, idv), q1 = _mm512_mul_ps(x1, idv);
    const __mmask16 bad0 = _mm512_cmp_ps_mask(q0, q0, _CMP_UNORD_Q);
    const __mmask16 bad1 = _mm512_cmp_ps_mask(q1, q1, _CMP_UNORD_Q);
    q0 = _mm512_mask_mov_ps(q0, bad0, zero);
    q1 = _mm512_mask_mov_ps(q1, bad1, zero);
    const __mmask16 hi0 = _mm512_cmp_ps_mask(q0, _mm512_set1_ps(127.5f), _CMP_GE_OQ);
    const __mmask16 hi1 = _mm512_cmp_ps_mask(q1, _mm512_set1_ps(127.5f), _CMP_GE_OQ);
    const __mmask16 lo0 = _mm512_cmp_ps_mask(q0, _mm512_set1_ps(-127.5f), _CMP_LE_OQ);
    const __mmask16 lo1 = _mm512_cmp_ps_mask(q1, _mm512_set1_ps(-127.5f), _CMP_LE_OQ);
    __m512i i0 = _mm512_cvt_roundps_epi32(q0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512i i1 = _mm512_cvt_roundps_epi32(q1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    i0 = _mm512_mask_mov_epi32(i0, hi0, _mm512_set1_epi32(127));
    i1 = _mm512_mask_mov_epi32(i1, hi1, _mm512_set1_epi32(127));
    i0 = _mm512_mask_mov_epi32(i0, lo0, _mm512_set1_epi32(-127));
    i1 = _mm512_mask_mov_epi32(i1, lo1, _mm512_set1_epi32(-127));
    i0 = _mm512_mask_mov_epi32(i0, bad0, _mm512_setzero_si512());
    i1 = _mm512_mask_mov_epi32(i1, bad1, _mm512_setzero_si512());
    _mm_storeu_si128((__m128i*) (ob + 2), _mm512_cvtsepi32_epi8(i0));
    _mm_storeu_si128((__m128i*) (ob + 18), _mm512_cvtsepi32_epi8(i1));
}

// The pinned tanh/relu2 branch structure, with each arithmetic operation mapped to its explicit AVX-512 counterpart.
// Inactive lanes use safe inputs so the unmasked polynomial FMAs cannot affect the selected branch; the final NaN
// clamp is the same ternary positive clamp as relu2_pinned, including signed zero.
inline __m512 relu2_vec(__m512 u, __m512 capv) {
    const __m512 zero = _mm512_setzero_ps(), one = _mm512_set1_ps(1.0f);
    const __m512 half = _mm512_set1_ps(0.5f), nine = _mm512_set1_ps(9.0f);
    const __m512 x = _mm512_div_ps(u, capv);
    const __mmask16 nan = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
    const __m512 a = abs_vec(x);
    const __mmask16 small = _mm512_cmp_ps_mask(a, half, _CMP_LT_OQ);
    const __mmask16 sat = _mm512_cmp_ps_mask(a, nine, _CMP_GE_OQ);
    const __mmask16 large = _mm512_cmp_ps_mask(a, half, _CMP_GE_OQ) & ~sat & ~nan;

    const __m512 as = _mm512_mask_mov_ps(zero, small, a);
    const __m512 t = _mm512_mul_ps(as, as);
    __m512 p = _mm512_set1_ps(detail::f32_from_bits(0xbbd9e7cdu));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(detail::f32_from_bits(0x3cae78acu)));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(detail::f32_from_bits(0xbd5cc4bcu)));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(detail::f32_from_bits(0x3e088787u)));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(detail::f32_from_bits(0xbeaaaaa8u)));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(detail::f32_from_bits(0x3f800000u)));
    const __m512 small_t = copy_sign_vec(_mm512_mul_ps(as, p), x);

    const __m512 z = _mm512_mul_ps(a, _mm512_set1_ps(2.0f));
    const __m512 w = _mm512_mul_ps(z, _mm512_set1_ps(detail::f32_from_bits(0x3fb8aa3bu)));
    const __m512 zs = _mm512_mask_mov_ps(one, large, z);
    const __m512 ws = _mm512_mask_mov_ps(one, large, w);
    const __m512i n = _mm512_cvt_roundps_epi32(ws, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 nf = _mm512_cvtepi32_ps(n);
    const __m512 negnf = _mm512_castsi512_ps(
        _mm512_xor_si512(_mm512_castps_si512(nf), _mm512_set1_epi32((int) 0x80000000u)));
    const __m512 f1 = _mm512_fmadd_ps(negnf, _mm512_set1_ps(detail::f32_from_bits(0x3f317218u)), zs);
    const __m512 f2 = _mm512_fmadd_ps(negnf, _mm512_set1_ps(detail::f32_from_bits(0xb102e308u)), f1);
    __m512 e = _mm512_set1_ps(detail::f32_from_bits(0x394f3f14u));
    e = _mm512_fmadd_ps(e, f2, _mm512_set1_ps(detail::f32_from_bits(0x3ab6cceeu)));
    e = _mm512_fmadd_ps(e, f2, _mm512_set1_ps(detail::f32_from_bits(0x3c08898au)));
    e = _mm512_fmadd_ps(e, f2, _mm512_set1_ps(detail::f32_from_bits(0x3d2aaa3bu)));
    e = _mm512_fmadd_ps(e, f2, _mm512_set1_ps(detail::f32_from_bits(0x3e2aaaaau)));
    e = _mm512_fmadd_ps(e, f2, _mm512_set1_ps(detail::f32_from_bits(0x3f000000u)));
    e = _mm512_fmadd_ps(e, f2, _mm512_set1_ps(detail::f32_from_bits(0x3f800000u)));
    e = _mm512_fmadd_ps(e, f2, _mm512_set1_ps(detail::f32_from_bits(0x3f800000u)));
    __m512i eb = _mm512_castps_si512(e);
    eb = _mm512_add_epi32(eb, _mm512_slli_epi32(n, 23));
    const __m512 E = _mm512_castsi512_ps(eb);
    const __m512 r = _mm512_div_ps(_mm512_sub_ps(E, one), _mm512_add_ps(E, one));
    const __m512 large_t = copy_sign_vec(r, x);
    const __m512 sat_t = copy_sign_vec(one, x);

    __m512 th = sat_t;
    th = _mm512_mask_mov_ps(th, small, small_t);
    th = _mm512_mask_mov_ps(th, large, large_t);
    const __m512 v = _mm512_mul_ps(capv, th);
    const __mmask16 positive = _mm512_cmp_ps_mask(v, zero, _CMP_GT_OQ);
    const __m512 clamped = _mm512_mask_mov_ps(zero, positive, v);
    __m512 h = _mm512_mul_ps(clamped, clamped);
    h = _mm512_mask_mov_ps(h, nan, zero);
    return h;
}

}  // namespace

void native_mxfp4_rows_precise_avx512(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                                      float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int m = (nt - t0 < kMaxT) ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (m) {
            case 1: rows<1>(w, row_bytes, n, a, o, r0, r1); break;
            case 2: rows<2>(w, row_bytes, n, a, o, r0, r1); break;
            case 3: rows<3>(w, row_bytes, n, a, o, r0, r1); break;
            default: rows<4>(w, row_bytes, n, a, o, r0, r1); break;
        }
    }
}

void quantize_q8_0_precise_avx512(const float* x, void* dst, int64_t n) {
    uint8_t* out = (uint8_t*) dst;
    for (int64_t b = 0; b < n; b += 32)
        quantize_block_avx512(x + b, out + (size_t) (b >> 5) * sizeof(block_q8_0));
}

void relu2_pinned_avx512(float* x, int n, float cap) {
    const __m512 cv = _mm512_set1_ps(cap);
    int i = 0;
    for (; i + 16 <= n; i += 16) _mm512_storeu_ps(x + i, relu2_vec(_mm512_loadu_ps(x + i), cv));
    for (; i < n; ++i) x[i] = basalt::kernels::relu2_pinned(x[i], cap);
}

}  // namespace basalt::kernels::cpu
