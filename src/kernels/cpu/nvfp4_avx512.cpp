// src/kernels/cpu/nvfp4_avx512.cpp - NVFP4 expert rows against Q8_0 activations, several tokens at once.
//
// The ggml dot (ggml_vec_dot_nvfp4_q8_0, AVX-512 branch) is single-token: every token re-decodes the codes and
// rebuilds the scales.  Here a block's codes, sign mask and UE4M3 scales are decoded once and every token applies
// them with a masked subtract and one VNNI dot.  Per token and row the arithmetic is the ggml dot's: the same
// int32 sums per 4 bytes (dpbusd equals maddubs + madd at these magnitudes), the same per-lane fp32 products
// d_y * scale, the same fused accumulation across blocks and the same final reduction, so results are bitwise equal.
#include "basalt/kernels/cpu/nvfp4_avx512.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <bit>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

// UE4M3 scale as ggml's dot decodes it (nvfp4_scale in ggml_cpu_dots.c), one entry per 7-bit code.  Built at compile
// time: this file is compiled for AVX-512, and a static constructor here would run before the CPU is checked.
struct ScaleLut {
    float v[128];
    constexpr ScaleLut() : v{} {
        for (uint32_t x = 0; x < 128; ++x) {
            const uint32_t e = x >> 3, m = x & 7;
            if (x == 0 || x == 0x7F) v[x] = 0.0f;
            else if (e == 0) v[x] = (float) m * (1.0f / 1024.0f);
            else v[x] = std::bit_cast<float>((uint32_t) (((e + 119) << 23) | (m << 20)));
        }
    }
};
constexpr ScaleLut kLut{};

alignas(16) constexpr int8_t kAbsFp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12};

// Largest row the per-token scale buffer covers (values), and the tokens one pass takes.
constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

// The tokens' expanded Q8_0 scales, one buffer per worker thread.
float* scale_buf() {
    alignas(64) static thread_local float buf[kMaxT * kMaxN / 4];
    return buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

// One decoded weight block: |w| bytes, 64-bit sign mask, and 16-lane fp32 scale (sub-block s on lanes 4s..4s+3).
// Note: for code 8 (-0), aw == 0 so negating the activation produces 0 in dpbusd (bitwise identical to +0).
// Using kLut offloads UE4M3 scale decoding to the integer/load pipes, leaving SIMD pipes free for VNNI/FMA.
BASALT_FORCEINLINE void decode_blk(const block_nvfp4* x, __m512i abs_values, __m256i m4b, __m512i perm_idx, __m512i bit3,
                              __m512i lane, __m512i& aw, __mmask64& sm, __m512& ws) {
    const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
    const __m256i lo = _mm256_and_si256(q, m4b);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
    const __m512i codes = _mm512_permutex2var_epi64(_mm512_castsi256_si512(lo), perm_idx, _mm512_castsi256_si512(hi));
    aw = _mm512_shuffle_epi8(abs_values, codes);
    sm = _mm512_test_epi8_mask(codes, bit3);
    uint32_t d4;
    std::memcpy(&d4, x->d, 4);
    const __m128 s = _mm_setr_ps(kLut.v[d4 & 0x7Fu], kLut.v[(d4 >> 8) & 0x7Fu], kLut.v[(d4 >> 16) & 0x7Fu],
                                 kLut.v[(d4 >> 24) & 0x7Fu]);
    ws = _mm512_permutexvar_ps(lane, _mm512_castps128_ps512(s));
}

// Horizontal sum of 4 __m512 accumulators in the exact same pairwise tree order as _mm512_reduce_add_ps.
BASALT_FORCEINLINE __m128 reduce_add_4(__m512 v0, __m512 v1, __m512 v2, __m512 v3) {
    const __m256 a0 = _mm256_add_ps(_mm512_castps512_ps256(v0), _mm512_extractf32x8_ps(v0, 1));
    const __m256 a1 = _mm256_add_ps(_mm512_castps512_ps256(v1), _mm512_extractf32x8_ps(v1, 1));
    const __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(v2), _mm512_extractf32x8_ps(v2, 1));
    const __m256 a3 = _mm256_add_ps(_mm512_castps512_ps256(v3), _mm512_extractf32x8_ps(v3, 1));
    __m128 b0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    __m128 b1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
    __m128 b2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
    __m128 b3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
    _MM_TRANSPOSE4_PS(b0, b1, b2, b3);
    return _mm_add_ps(_mm_add_ps(b0, b2), _mm_add_ps(b1, b3));
}

// Per token: the activation's Q8_0 scales as fp32, d0 on lanes 0..7 and d1 on lanes 8..15 for each NVFP4 block.
// Packed per token: dv + t * 16 * nb.
template <int NT>
inline void token_scales(const block_q8_0* const* y, int nb, float* dv) {
    for (int t = 0; t < NT; ++t) {
        const block_q8_0* yt = y[t];
        float* dst = dv + 16 * (size_t) t * nb;
        int ib = 0;
        for (; ib + 4 <= nb; ib += 4) {
            const __m128i h8 = _mm_setr_epi16(
                (short) yt[2 * ib + 0].d, (short) yt[2 * ib + 1].d,
                (short) yt[2 * ib + 2].d, (short) yt[2 * ib + 3].d,
                (short) yt[2 * ib + 4].d, (short) yt[2 * ib + 5].d,
                (short) yt[2 * ib + 6].d, (short) yt[2 * ib + 7].d);
            const __m256 f8 = _mm256_cvtph_ps(h8);
            alignas(32) float sc[8];
            _mm256_store_ps(sc, f8);
            for (int j = 0; j < 4; ++j) {
                const __m256 d0 = _mm256_set1_ps(sc[2 * j]);
                const __m256 d1 = _mm256_set1_ps(sc[2 * j + 1]);
                _mm512_store_ps(dst + 16 * (ib + j), _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1));
            }
        }
        for (; ib < nb; ++ib) {
            const __m256 d0 = _mm256_set1_ps(h2f(yt[2 * ib].d));
            const __m256 d1 = _mm256_set1_ps(h2f(yt[2 * ib + 1].d));
            _mm512_store_ps(dst + 16 * ib, _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1));
        }
    }
}

// Explicit register-backed row accumulator for 1..8 tokens: scalar __m512 members keep the accumulators in ZMM
// registers instead of spilling an indexed __m512 acc[R][NT] array to the stack.
template <int NT>
struct RowAcc {
    __m512 v0 = _mm512_setzero_ps();
    __m512 v1 = _mm512_setzero_ps();
    __m512 v2 = _mm512_setzero_ps();
    __m512 v3 = _mm512_setzero_ps();
    __m512 v4 = _mm512_setzero_ps();
    __m512 v5 = _mm512_setzero_ps();
    __m512 v6 = _mm512_setzero_ps();
    __m512 v7 = _mm512_setzero_ps();

    BASALT_FORCEINLINE __m512& at(int t) {
        if constexpr (NT > 0) { if (t == 0) return v0; }
        if constexpr (NT > 1) { if (t == 1) return v1; }
        if constexpr (NT > 2) { if (t == 2) return v2; }
        if constexpr (NT > 3) { if (t == 3) return v3; }
        if constexpr (NT > 4) { if (t == 4) return v4; }
        if constexpr (NT > 5) { if (t == 5) return v5; }
        if constexpr (NT > 6) { if (t == 6) return v6; }
        return v7;
    }
};

// One token's FMA step: sa = mask_neg(a, sm); p = dpbusd(0, aw, sa); acc = fmadd(d * ws, cvt(p), acc).
BASALT_FORCEINLINE void fma_tok(__m512& acc, __m512i a, __m512 d, __m512i aw, __mmask64 sm, __m512 ws, __m512i zero) {
    const __m512i sa = _mm512_mask_sub_epi8(a, sm, zero, a);
    const __m512i p = _mm512_dpbusd_epi32(zero, aw, sa);
    acc = _mm512_fmadd_ps(_mm512_mul_ps(d, ws), _mm512_cvtepi32_ps(p), acc);
}

BASALT_FORCEINLINE __m512i load_act(const block_q8_0* yt, int ib) {
    return _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) yt[2 * ib].qs)),
        _mm256_loadu_si256((const __m256i*) yt[2 * ib + 1].qs), 1);
}

template <int NT>
BASALT_FORCEINLINE void step_row_cached(RowAcc<NT>& acc, const block_nvfp4* wp, int ib, int nb,
                                   const float* dv, __m512i a0, __m512i a1, __m512i a2, __m512i a3,
                                   __m512i abs_values, __m256i m4b, __m512i perm_idx, __m512i bit3,
                                   __m512i lane, __m512i zero) {
    __m512i aw;
    __mmask64 sm;
    __m512 ws;
    decode_blk(wp + ib, abs_values, m4b, perm_idx, bit3, lane, aw, sm, ws);
    const size_t base = 16 * (size_t) ib;
    const size_t stride = 16 * (size_t) nb;
    if constexpr (NT >= 1) fma_tok(acc.v0, a0, _mm512_load_ps(dv + base), aw, sm, ws, zero);
    if constexpr (NT >= 2) fma_tok(acc.v1, a1, _mm512_load_ps(dv + base + stride), aw, sm, ws, zero);
    if constexpr (NT >= 3) fma_tok(acc.v2, a2, _mm512_load_ps(dv + base + 2 * stride), aw, sm, ws, zero);
    if constexpr (NT >= 4) fma_tok(acc.v3, a3, _mm512_load_ps(dv + base + 3 * stride), aw, sm, ws, zero);
}

template <int NT>
BASALT_FORCEINLINE void step_row_load(RowAcc<NT>& acc, const block_nvfp4* wp, int ib, int nb,
                                 const block_q8_0* const* y, const float* dv,
                                 __m512i abs_values, __m256i m4b, __m512i perm_idx, __m512i bit3,
                                 __m512i lane, __m512i zero) {
    __m512i aw;
    __mmask64 sm;
    __m512 ws;
    decode_blk(wp + ib, abs_values, m4b, perm_idx, bit3, lane, aw, sm, ws);
    const size_t base = 16 * (size_t) ib;
    const size_t stride = 16 * (size_t) nb;
    if constexpr (NT >= 1) fma_tok(acc.v0, load_act(y[0], ib), _mm512_load_ps(dv + base + 0 * stride), aw, sm, ws, zero);
    if constexpr (NT >= 2) fma_tok(acc.v1, load_act(y[1], ib), _mm512_load_ps(dv + base + 1 * stride), aw, sm, ws, zero);
    if constexpr (NT >= 3) fma_tok(acc.v2, load_act(y[2], ib), _mm512_load_ps(dv + base + 2 * stride), aw, sm, ws, zero);
    if constexpr (NT >= 4) fma_tok(acc.v3, load_act(y[3], ib), _mm512_load_ps(dv + base + 3 * stride), aw, sm, ws, zero);
    if constexpr (NT >= 5) fma_tok(acc.v4, load_act(y[4], ib), _mm512_load_ps(dv + base + 4 * stride), aw, sm, ws, zero);
    if constexpr (NT >= 6) fma_tok(acc.v5, load_act(y[5], ib), _mm512_load_ps(dv + base + 5 * stride), aw, sm, ws, zero);
    if constexpr (NT >= 7) fma_tok(acc.v6, load_act(y[6], ib), _mm512_load_ps(dv + base + 6 * stride), aw, sm, ws, zero);
    if constexpr (NT >= 8) fma_tok(acc.v7, load_act(y[7], ib), _mm512_load_ps(dv + base + 7 * stride), aw, sm, ws, zero);
}

template <int NT>
BASALT_FORCEINLINE void reduce_row(const RowAcc<NT>& acc, float* out_t) {
    if constexpr (NT >= 1) out_t[0] = _mm512_reduce_add_ps(acc.v0);
    if constexpr (NT >= 2) out_t[1] = _mm512_reduce_add_ps(acc.v1);
    if constexpr (NT >= 3) out_t[2] = _mm512_reduce_add_ps(acc.v2);
    if constexpr (NT >= 4) out_t[3] = _mm512_reduce_add_ps(acc.v3);
    if constexpr (NT >= 5) out_t[4] = _mm512_reduce_add_ps(acc.v4);
    if constexpr (NT >= 6) out_t[5] = _mm512_reduce_add_ps(acc.v5);
    if constexpr (NT >= 7) out_t[6] = _mm512_reduce_add_ps(acc.v6);
    if constexpr (NT >= 8) out_t[7] = _mm512_reduce_add_ps(acc.v7);
}

template <int NT>
BASALT_FORCEINLINE void reduce_4rows(const RowAcc<NT>& r0, const RowAcc<NT>& r1, const RowAcc<NT>& r2, const RowAcc<NT>& r3,
                                float (*res)[kMaxT]) {
    auto do_t = [&](int t, __m512 a, __m512 b, __m512 c, __m512 d) {
        alignas(16) float tmp[4];
        _mm_store_ps(tmp, reduce_add_4(a, b, c, d));
        res[0][t] = tmp[0]; res[1][t] = tmp[1]; res[2][t] = tmp[2]; res[3][t] = tmp[3];
    };
    if constexpr (NT >= 1) do_t(0, r0.v0, r1.v0, r2.v0, r3.v0);
    if constexpr (NT >= 2) do_t(1, r0.v1, r1.v1, r2.v1, r3.v1);
    if constexpr (NT >= 3) do_t(2, r0.v2, r1.v2, r2.v2, r3.v2);
    if constexpr (NT >= 4) do_t(3, r0.v3, r1.v3, r2.v3, r3.v3);
    if constexpr (NT >= 5) do_t(4, r0.v4, r1.v4, r2.v4, r3.v4);
    if constexpr (NT >= 6) do_t(5, r0.v5, r1.v5, r2.v5, r3.v5);
    if constexpr (NT >= 7) do_t(6, r0.v6, r1.v6, r2.v6, r3.v6);
    if constexpr (NT >= 8) do_t(7, r0.v7, r1.v7, r2.v7, r3.v7);
}

// R rows (each its own block pointer) against NT tokens: res[k][t].
// Scalar-named RowAcc variables keep ZMM accumulators in registers without stack spills.
template <int R, int NT>
BASALT_FORCEINLINE void rows_dot(const block_nvfp4* const* w, int nb, const block_q8_0* const* y, const float* dv,
                            float (*res)[kMaxT]) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i abs_values = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kAbsFp4));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m512i perm_idx = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    const __m512i bit3 = _mm512_set1_epi8(0x08);
    const __m512i lane = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);

    if constexpr (R == 4 && NT <= 4) {
        RowAcc<NT> r0, r1, r2, r3;
        const block_nvfp4 *w0 = w[0], *w1 = w[1], *w2 = w[2], *w3 = w[3];
        for (int ib = 0; ib < nb; ++ib) {
            __m512i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            if constexpr (NT >= 1) a0 = load_act(y[0], ib);
            if constexpr (NT >= 2) a1 = load_act(y[1], ib);
            if constexpr (NT >= 3) a2 = load_act(y[2], ib);
            if constexpr (NT >= 4) a3 = load_act(y[3], ib);
            step_row_cached<NT>(r0, w0, ib, nb, dv, a0, a1, a2, a3, abs_values, m4b, perm_idx, bit3, lane, zero);
            step_row_cached<NT>(r1, w1, ib, nb, dv, a0, a1, a2, a3, abs_values, m4b, perm_idx, bit3, lane, zero);
            step_row_cached<NT>(r2, w2, ib, nb, dv, a0, a1, a2, a3, abs_values, m4b, perm_idx, bit3, lane, zero);
            step_row_cached<NT>(r3, w3, ib, nb, dv, a0, a1, a2, a3, abs_values, m4b, perm_idx, bit3, lane, zero);
        }
        reduce_4rows<NT>(r0, r1, r2, r3, res);
    } else if constexpr (R == 8 && NT <= 2) {
        RowAcc<NT> r0, r1, r2, r3, r4, r5, r6, r7;
        const block_nvfp4 *w0 = w[0], *w1 = w[1], *w2 = w[2], *w3 = w[3];
        const block_nvfp4 *w4 = w[4], *w5 = w[5], *w6 = w[6], *w7 = w[7];
        for (int ib = 0; ib < nb; ++ib) {
            __m512i a0 = zero, a1 = zero;
            if constexpr (NT >= 1) a0 = load_act(y[0], ib);
            if constexpr (NT >= 2) a1 = load_act(y[1], ib);
            step_row_cached<NT>(r0, w0, ib, nb, dv, a0, a1, zero, zero, abs_values, m4b, perm_idx, bit3, lane, zero);
            step_row_cached<NT>(r1, w1, ib, nb, dv, a0, a1, zero, zero, abs_values, m4b, perm_idx, bit3, lane, zero);
            step_row_cached<NT>(r2, w2, ib, nb, dv, a0, a1, zero, zero, abs_values, m4b, perm_idx, bit3, lane, zero);
            step_row_cached<NT>(r3, w3, ib, nb, dv, a0, a1, zero, zero, abs_values, m4b, perm_idx, bit3, lane, zero);
            step_row_cached<NT>(r4, w4, ib, nb, dv, a0, a1, zero, zero, abs_values, m4b, perm_idx, bit3, lane, zero);
            step_row_cached<NT>(r5, w5, ib, nb, dv, a0, a1, zero, zero, abs_values, m4b, perm_idx, bit3, lane, zero);
            step_row_cached<NT>(r6, w6, ib, nb, dv, a0, a1, zero, zero, abs_values, m4b, perm_idx, bit3, lane, zero);
            step_row_cached<NT>(r7, w7, ib, nb, dv, a0, a1, zero, zero, abs_values, m4b, perm_idx, bit3, lane, zero);
        }
        reduce_4rows<NT>(r0, r1, r2, r3, res);
        reduce_4rows<NT>(r4, r5, r6, r7, res + 4);
    } else if constexpr (R == 2) {
        RowAcc<NT> r0, r1;
        const block_nvfp4 *w0 = w[0], *w1 = w[1];
        const size_t stride = 16 * (size_t) nb;
        for (int ib = 0; ib < nb; ++ib) {
            __m512i aw0, aw1;
            __mmask64 sm0, sm1;
            __m512 ws0, ws1;
            decode_blk(w0 + ib, abs_values, m4b, perm_idx, bit3, lane, aw0, sm0, ws0);
            decode_blk(w1 + ib, abs_values, m4b, perm_idx, bit3, lane, aw1, sm1, ws1);
            const size_t base = 16 * (size_t) ib;
            auto do_pair = [&](__m512& c0, __m512& c1, int t) {
                const __m512i a = load_act(y[t], ib);
                const __m512 d = _mm512_load_ps(dv + base + (size_t) t * stride);
                fma_tok(c0, a, d, aw0, sm0, ws0, zero);
                fma_tok(c1, a, d, aw1, sm1, ws1, zero);
            };
            if constexpr (NT >= 1) do_pair(r0.v0, r1.v0, 0);
            if constexpr (NT >= 2) do_pair(r0.v1, r1.v1, 1);
            if constexpr (NT >= 3) do_pair(r0.v2, r1.v2, 2);
            if constexpr (NT >= 4) do_pair(r0.v3, r1.v3, 3);
            if constexpr (NT >= 5) do_pair(r0.v4, r1.v4, 4);
            if constexpr (NT >= 6) do_pair(r0.v5, r1.v5, 5);
            if constexpr (NT >= 7) do_pair(r0.v6, r1.v6, 6);
            if constexpr (NT >= 8) do_pair(r0.v7, r1.v7, 7);
        }
        reduce_row<NT>(r0, res[0]);
        reduce_row<NT>(r1, res[1]);
    } else {
        RowAcc<NT> r0;
        const block_nvfp4* w0 = w[0];
        for (int ib = 0; ib < nb; ++ib) {
            step_row_load<NT>(r0, w0, ib, nb, y, dv, abs_values, m4b, perm_idx, bit3, lane, zero);
        }
        reduce_row<NT>(r0, res[0]);
    }
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
             const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    float* dv = scale_buf();
    token_scales<NT>(y, nb, dv);
    int r = r0;
    if constexpr (NT <= 4) {
        float res[4][kMaxT];
        for (; r + 2 <= r1; r += 2) {
            const block_nvfp4* w[4] = {
                (const block_nvfp4*) (blob + (size_t) r * gu_row),
                (const block_nvfp4*) (blob + up_off + (size_t) r * gu_row),
                (const block_nvfp4*) (blob + (size_t) (r + 1) * gu_row),
                (const block_nvfp4*) (blob + up_off + (size_t) (r + 1) * gu_row),
            };
            rows_dot<4, NT>(w, nb, y, dv, res);
            for (int t = 0; t < NT; ++t) {
                ff[t][r] = swiglu(glu, res[0][t] * sg, res[1][t] * su);
                ff[t][r + 1] = swiglu(glu, res[2][t] * sg, res[3][t] * su);
            }
        }
    }
    float res2[2][kMaxT];
    for (; r < r1; ++r) {
        const block_nvfp4* w[2] = {(const block_nvfp4*) (blob + (size_t) r * gu_row),
                                   (const block_nvfp4*) (blob + up_off + (size_t) r * gu_row)};
        rows_dot<2, NT>(w, nb, y, dv, res2);
        for (int t = 0; t < NT; ++t) {
            ff[t][r] = swiglu(glu, res2[0][t] * sg, res2[1][t] * su);
        }
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, float sd, const void* const* act, float* const* out, int r0,
               int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    float* dv = scale_buf();
    token_scales<NT>(y, nb, dv);
    int r = r0;
    if constexpr (NT <= 2) {
        float res8[8][kMaxT];
        for (; r + 8 <= r1; r += 8) {
            const block_nvfp4* w[8] = {
                (const block_nvfp4*) (w0 + (size_t) (r + 0) * row_bytes),
                (const block_nvfp4*) (w0 + (size_t) (r + 1) * row_bytes),
                (const block_nvfp4*) (w0 + (size_t) (r + 2) * row_bytes),
                (const block_nvfp4*) (w0 + (size_t) (r + 3) * row_bytes),
                (const block_nvfp4*) (w0 + (size_t) (r + 4) * row_bytes),
                (const block_nvfp4*) (w0 + (size_t) (r + 5) * row_bytes),
                (const block_nvfp4*) (w0 + (size_t) (r + 6) * row_bytes),
                (const block_nvfp4*) (w0 + (size_t) (r + 7) * row_bytes),
            };
            rows_dot<8, NT>(w, nb, y, dv, res8);
            for (int t = 0; t < NT; ++t)
                for (int k = 0; k < 8; ++k) out[t][r + k] = res8[k][t] * sd;
        }
    }
    if constexpr (NT <= 4) {
        float res4[4][kMaxT];
        for (; r + 4 <= r1; r += 4) {
            const block_nvfp4* w[4] = {
                (const block_nvfp4*) (w0 + (size_t) (r + 0) * row_bytes),
                (const block_nvfp4*) (w0 + (size_t) (r + 1) * row_bytes),
                (const block_nvfp4*) (w0 + (size_t) (r + 2) * row_bytes),
                (const block_nvfp4*) (w0 + (size_t) (r + 3) * row_bytes),
            };
            rows_dot<4, NT>(w, nb, y, dv, res4);
            for (int t = 0; t < NT; ++t) {
                out[t][r + 0] = res4[0][t] * sd;
                out[t][r + 1] = res4[1][t] * sd;
                out[t][r + 2] = res4[2][t] * sd;
                out[t][r + 3] = res4[3][t] * sd;
            }
        }
    }
    float res2[2][kMaxT];
    for (; r + 2 <= r1; r += 2) {
        const block_nvfp4* w[2] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes),
                                   (const block_nvfp4*) (w0 + (size_t) (r + 1) * row_bytes)};
        rows_dot<2, NT>(w, nb, y, dv, res2);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res2[0][t] * sd;
            out[t][r + 1] = res2[1][t] * sd;
        }
    }
    if (r < r1) {
        const block_nvfp4* w[1] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes)};
        rows_dot<1, NT>(w, nb, y, dv, res2);
        for (int t = 0; t < NT; ++t) out[t][r] = res2[0][t] * sd;
    }
}

}  // namespace

bool nvfp4_512_fits(int n_embd, int n_ff) noexcept {
    return n_embd % QK_NVFP4 == 0 && n_ff % QK_NVFP4 == 0 && n_embd <= kMaxN && n_ff <= kMaxN;
}

void nvfp4_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            default: gu_rows<8>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
        }
    }
}

void nvfp4_512_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                         float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 5: down_rows<5>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 6: down_rows<6>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 7: down_rows<7>(w, row_bytes, n, sd, a, o, r0, r1); break;
            default: down_rows<8>(w, row_bytes, n, sd, a, o, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
