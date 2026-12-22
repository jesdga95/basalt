// src/kernels/cpu/mxfp4_avx512.cpp - MXFP4 expert rows against Q8_0 activations, several tokens at once, in 512-bit
// lanes (AVX-512 VNNI).
//
// Each pair of block_mxfp4 (64 values = 2 Q8_0 blocks) is decoded once into unsigned biased bytes (kvalues_mxfp4 + 12
// in [0..24]) in one 512-bit vector for all NT tokens.  Each token precomputes `seed = -12 * four-wise byte sums of a`,
// so every (row, token) pair needs only one `vpdpbusd(seed, wu, a)` and one `vfmadd231ps` without sign-mask flips.
// Low 256 bits hold ggml's `accum1`, high 256 bits hold `accum2`, and the final reduction folds them with the same
// `hsum_float_8(accum1 + accum2)` as `ggml_vec_dot_mxfp4_q8_0`, so every output float is bitwise identical to ggml's
// single-token dot for all valid Q8_0 activations (bytes in [-127, 127]).
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "sectors/down.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

// E8M0 half-scales as ggml's dot decodes them (GGML_CPU_E8M0_TO_FP32_HALF). Built at compile time so no static
// constructor runs in an AVX-512 translation unit before CPUID probing.
struct E8M0HalfLut {
    float v[256];
    constexpr E8M0HalfLut() : v{} {
        for (uint32_t x = 0; x < 256; ++x) {
            const uint32_t bits = x < 2 ? (0x00200000u << x) : ((x - 1u) << 23);
            v[x] = std::bit_cast<float>(bits);
        }
    }
};
constexpr E8M0HalfLut kE8m0Lut{};

// kvalues_mxfp4 + 12 in [0..24], so every weight byte is unsigned for vpdpbusd without sign-mask flips.
// For any Q8_0 byte y in [-128, 127], sum_4 (w + 12) * y - 12 * sum_4 y == sum_4 w * y exactly in int32.
alignas(16) constexpr uint8_t kValuesU8[16] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

// Pre-packed Q8_0 pair for 64 values (2 block_q8_0) per token: low 256 bits = block 2*ip, high 256 bits = 2*ip + 1.
// `seed` holds -12 * four-wise byte sums of `a` to cancel the +12 unsigned weight bias in one vpdpbusd.
struct alignas(64) TokPair512 {
    __m512i a;
    __m512i seed;
    __m512 d;
};

TokPair512* tok_buf() {
    alignas(64) static thread_local TokPair512 buf[kMaxT * kMaxN / 64];
    return buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

inline float hsum16(__m512 x) {
    return hsum8(_mm256_add_ps(_mm512_castps512_ps256(x), _mm512_extractf32x8_ps(x, 1)));
}

struct DecPair {
    __m512i wu;
    __m512 ws;
};

// One decoded pair of block_mxfp4 (64 values): unsigned biased weights (kvalues_mxfp4 + 12 in [0..24]) and 16-lane
// E8M0 half-scales. Broadcasts each 16-byte block directly into ZMM lanes to avoid ymm->zmm stack store-forwarding.
BASALT_FORCEINLINE DecPair decode_pair(const block_mxfp4* x, const __m512i values_u8, const __m512i m4b,
                                       const __mmask16 hi_half, const __mmask32 hi_nibble) {
    const __m512i b0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) x[0].qs));
    const __m512i repeated = _mm512_mask_broadcast_i32x4(b0, hi_half, _mm_loadu_si128((const __m128i*) x[1].qs));
    const __m512i nibbles = _mm512_mask_srli_epi16(repeated, hi_nibble, repeated, 4);
    const __m512i wu = _mm512_shuffle_epi8(values_u8, _mm512_and_si512(nibbles, m4b));
    const __m512 s0 = _mm512_set1_ps(kE8m0Lut.v[x[0].e]);
    const __m512 ws = _mm512_mask_broadcastss_ps(s0, hi_half, _mm_load_ss(&kE8m0Lut.v[x[1].e]));
    return {wu, ws};
}

template <int NT>
BASALT_NOINLINE void prep_tokens(const block_q8_0* const* y, int npairs, TokPair512* tb) {
    const __m512i bias = _mm512_set1_epi8(12);
    const __m512i zero = _mm512_setzero_si512();
    const __mmask8 hi_256 = (__mmask8) 0xf0u;
    const __mmask16 hi_half = (__mmask16) 0xff00u;
    for (int ip = 0; ip < npairs; ++ip) {
        for (int t = 0; t < NT; ++t) {
            TokPair512& dst = tb[(size_t) ip * NT + t];
            const __m512i a0 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) y[t][2 * ip + 0].qs));
            const __m512i a = _mm512_mask_broadcast_i64x4(
                a0, hi_256, _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 1].qs));
            dst.a = a;
            dst.seed = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, bias, a));
            const __m512 d0 = _mm512_set1_ps(h2f(y[t][2 * ip + 0].d));
            dst.d = _mm512_mask_broadcastss_ps(d0, hi_half, _mm_set_ss(h2f(y[t][2 * ip + 1].d)));
        }
    }
}

BASALT_FORCEINLINE __m512 fma_one_tok(__m512 acc, const DecPair& dp, const TokPair512& tok) {
    const __m512i p = _mm512_dpbusd_epi32(tok.seed, dp.wu, tok.a);
    return _mm512_fmadd_ps(_mm512_mul_ps(tok.d, dp.ws), _mm512_cvtepi32_ps(p), acc);
}

BASALT_FORCEINLINE void scale_add_one(float* p, __m512 v, __m512 s) {
    _mm512_store_ps(p, _mm512_fmadd_ps(v, s, _mm512_load_ps(p)));
}

// Named ZMM accumulator fields (up to 8 tokens) so MSVC scalar-replaces every accumulator into registers without
// allocating an indexable stack array.
template <int NT>
struct TokAcc {
    __m512 v0{}, v1{}, v2{}, v3{}, v4{}, v5{}, v6{}, v7{};

    BASALT_FORCEINLINE void zero() {
        const __m512 z = _mm512_setzero_ps();
        v0 = z;
        if constexpr (NT >= 2) v1 = z;
        if constexpr (NT >= 3) v2 = z;
        if constexpr (NT >= 4) v3 = z;
        if constexpr (NT >= 5) v4 = z;
        if constexpr (NT >= 6) v5 = z;
        if constexpr (NT >= 7) v6 = z;
        if constexpr (NT >= 8) v7 = z;
    }

    BASALT_FORCEINLINE void fma_pair(const DecPair& dp, const TokPair512* tk) {
        v0 = fma_one_tok(v0, dp, tk[0]);
        if constexpr (NT >= 2) v1 = fma_one_tok(v1, dp, tk[1]);
        if constexpr (NT >= 3) v2 = fma_one_tok(v2, dp, tk[2]);
        if constexpr (NT >= 4) v3 = fma_one_tok(v3, dp, tk[3]);
        if constexpr (NT >= 5) v4 = fma_one_tok(v4, dp, tk[4]);
        if constexpr (NT >= 6) v5 = fma_one_tok(v5, dp, tk[5]);
        if constexpr (NT >= 7) v6 = fma_one_tok(v6, dp, tk[6]);
        if constexpr (NT >= 8) v7 = fma_one_tok(v7, dp, tk[7]);
    }

    BASALT_FORCEINLINE void fma_w(const __m512 w, const float* const* ff, int col) {
        v0 = _mm512_fmadd_ps(w, _mm512_set1_ps(ff[0][col]), v0);
        if constexpr (NT >= 2) v1 = _mm512_fmadd_ps(w, _mm512_set1_ps(ff[1][col]), v1);
        if constexpr (NT >= 3) v2 = _mm512_fmadd_ps(w, _mm512_set1_ps(ff[2][col]), v2);
        if constexpr (NT >= 4) v3 = _mm512_fmadd_ps(w, _mm512_set1_ps(ff[3][col]), v3);
        if constexpr (NT >= 5) v4 = _mm512_fmadd_ps(w, _mm512_set1_ps(ff[4][col]), v4);
        if constexpr (NT >= 6) v5 = _mm512_fmadd_ps(w, _mm512_set1_ps(ff[5][col]), v5);
        if constexpr (NT >= 7) v6 = _mm512_fmadd_ps(w, _mm512_set1_ps(ff[6][col]), v6);
        if constexpr (NT >= 8) v7 = _mm512_fmadd_ps(w, _mm512_set1_ps(ff[7][col]), v7);
    }

    template <int STRIDE>
    BASALT_FORCEINLINE void scale_add_strip(const __m512 s, float (*acc_strip)[STRIDE], int off) const {
        scale_add_one(acc_strip[0] + off, v0, s);
        if constexpr (NT >= 2) scale_add_one(acc_strip[1] + off, v1, s);
        if constexpr (NT >= 3) scale_add_one(acc_strip[2] + off, v2, s);
        if constexpr (NT >= 4) scale_add_one(acc_strip[3] + off, v3, s);
        if constexpr (NT >= 5) scale_add_one(acc_strip[4] + off, v4, s);
        if constexpr (NT >= 6) scale_add_one(acc_strip[5] + off, v5, s);
        if constexpr (NT >= 7) scale_add_one(acc_strip[6] + off, v6, s);
        if constexpr (NT >= 8) scale_add_one(acc_strip[7] + off, v7, s);
    }

    BASALT_FORCEINLINE void store_hsum(float* dst) const {
        dst[0] = hsum16(v0);
        if constexpr (NT >= 2) dst[1] = hsum16(v1);
        if constexpr (NT >= 3) dst[2] = hsum16(v2);
        if constexpr (NT >= 4) dst[3] = hsum16(v3);
        if constexpr (NT >= 5) dst[4] = hsum16(v4);
        if constexpr (NT >= 6) dst[5] = hsum16(v5);
        if constexpr (NT >= 7) dst[6] = hsum16(v6);
        if constexpr (NT >= 8) dst[7] = hsum16(v7);
    }
};

// R rows against NT tokens: res[k][t]. R * NT <= 16 keeps every accumulator in a ZMM register; each row is decoded
// and accumulated in turn so only one decoded row (wu, ws) is live at once, avoiding ZMM stack spills across all
// (R, NT) combinations.
template <int R, int NT>
BASALT_NOINLINE void rows_dot(const block_mxfp4* const* w, int npairs, const TokPair512* tb, float (*res)[kMaxT]) {
    static_assert(R >= 1 && R <= 2 && R * NT <= 16, "accumulators fit the 32 ZMM registers with the decoded row");
    const __m512i values_u8 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kValuesU8));
    const __m512i m4b = _mm512_set1_epi8(0x0f);
    const __mmask16 hi_half = (__mmask16) 0xff00u;
    const __mmask32 hi_nibble = (__mmask32) 0xff00ff00u;

    const block_mxfp4* w0 = w[0];
    [[maybe_unused]] const block_mxfp4* w1 = R >= 2 ? w[1] : nullptr;

    TokAcc<NT> acc0;
    [[maybe_unused]] TokAcc<NT> acc1;
    acc0.zero();
    if constexpr (R >= 2) acc1.zero();

    for (int ip = 0; ip < npairs; ++ip) {
        const TokPair512* tk = tb + (size_t) ip * NT;
        if constexpr (NT == 1) {
            const __m512i a = tk[0].a;
            const __m512i seed = tk[0].seed;
            const __m512 d = tk[0].d;
            {
                const DecPair dp = decode_pair(w0 + 2 * ip, values_u8, m4b, hi_half, hi_nibble);
                acc0.v0 = _mm512_fmadd_ps(_mm512_mul_ps(d, dp.ws), _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(seed, dp.wu, a)), acc0.v0);
            }
            if constexpr (R >= 2) {
                const DecPair dp = decode_pair(w1 + 2 * ip, values_u8, m4b, hi_half, hi_nibble);
                acc1.v0 = _mm512_fmadd_ps(_mm512_mul_ps(d, dp.ws), _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(seed, dp.wu, a)), acc1.v0);
            }
        } else {
            acc0.fma_pair(decode_pair(w0 + 2 * ip, values_u8, m4b, hi_half, hi_nibble), tk);
            if constexpr (R >= 2) acc1.fma_pair(decode_pair(w1 + 2 * ip, values_u8, m4b, hi_half, hi_nibble), tk);
        }
    }
    acc0.store_hsum(res[0]);
    if constexpr (R >= 2) acc1.store_hsum(res[1]);
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu, const void* const* act,
             float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    TokPair512* tb = tok_buf();
    prep_tokens<NT>(y, npairs, tb);
    float res[2][kMaxT];
    for (int r = r0; r < r1; ++r) {
        const block_mxfp4* w[2] = {(const block_mxfp4*) (blob + (size_t) r * gu_row),
                                   (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row)};
        rows_dot<2, NT>(w, npairs, tb, res);
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, res[0][t], res[1][t]);
    }
}

// Main hot loop of down_rows: R rows per pass across [r0, r1_aligned), prefetching 2*R rows ahead into L1.
// Kept out-of-line as one loop frame so values_u8/m4b stay in ZMM registers across all rows without per-block call
// overhead or register interference from the R=2/R=1 tail paths.
template <int R, int NT>
BASALT_NOINLINE void down_rows_main(const uint8_t* w0, size_t row_bytes, int npairs, const TokPair512* tb,
                                    float* const* out, int r0, int r1) {
    static_assert(R >= 1 && R <= 4 && R * NT <= 16, "accumulators fit the 32 ZMM registers with the decoded row");
    const __m512i values_u8 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kValuesU8));
    const __m512i m4b = _mm512_set1_epi8(0x0f);
    const __mmask16 hi_half = (__mmask16) 0xff00u;
    const __mmask32 hi_nibble = (__mmask32) 0xff00ff00u;

    for (int r = r0; r + R <= r1; r += R) {
        const block_mxfp4* p0 = (const block_mxfp4*) (w0 + (size_t) (r + 0) * row_bytes);
        [[maybe_unused]] const block_mxfp4* p1 = R >= 2 ? (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes) : nullptr;
        [[maybe_unused]] const block_mxfp4* p2 = R >= 3 ? (const block_mxfp4*) (w0 + (size_t) (r + 2) * row_bytes) : nullptr;
        [[maybe_unused]] const block_mxfp4* p3 = R >= 4 ? (const block_mxfp4*) (w0 + (size_t) (r + 3) * row_bytes) : nullptr;
        const int pf_i0 = r + 2 * R + 0 < r1 ? r + 2 * R + 0 : r1 - 1;
        [[maybe_unused]] const int pf_i1 = r + 2 * R + 1 < r1 ? r + 2 * R + 1 : r1 - 1;
        [[maybe_unused]] const int pf_i2 = r + 2 * R + 2 < r1 ? r + 2 * R + 2 : r1 - 1;
        [[maybe_unused]] const int pf_i3 = r + 2 * R + 3 < r1 ? r + 2 * R + 3 : r1 - 1;
        const block_mxfp4* pf0 = (const block_mxfp4*) (w0 + (size_t) pf_i0 * row_bytes);
        [[maybe_unused]] const block_mxfp4* pf1 = R >= 2 ? (const block_mxfp4*) (w0 + (size_t) pf_i1 * row_bytes) : nullptr;
        [[maybe_unused]] const block_mxfp4* pf2 = R >= 3 ? (const block_mxfp4*) (w0 + (size_t) pf_i2 * row_bytes) : nullptr;
        [[maybe_unused]] const block_mxfp4* pf3 = R >= 4 ? (const block_mxfp4*) (w0 + (size_t) pf_i3 * row_bytes) : nullptr;

        TokAcc<NT> acc0;
        [[maybe_unused]] TokAcc<NT> acc1;
        [[maybe_unused]] TokAcc<NT> acc2;
        [[maybe_unused]] TokAcc<NT> acc3;
        acc0.zero();
        if constexpr (R >= 2) acc1.zero();
        if constexpr (R >= 3) acc2.zero();
        if constexpr (R >= 4) acc3.zero();

        for (int ip = 0; ip < npairs; ++ip) {
            if ((ip & 1) == 0) {
                _mm_prefetch((const char*) (pf0 + 2 * ip), _MM_HINT_T0);
                if constexpr (R >= 2) _mm_prefetch((const char*) (pf1 + 2 * ip), _MM_HINT_T0);
                if constexpr (R >= 3) _mm_prefetch((const char*) (pf2 + 2 * ip), _MM_HINT_T0);
                if constexpr (R >= 4) _mm_prefetch((const char*) (pf3 + 2 * ip), _MM_HINT_T0);
            }
            const TokPair512* tk = tb + (size_t) ip * NT;
            if constexpr (NT == 1) {
                const __m512i a = tk[0].a;
                const __m512i seed = tk[0].seed;
                const __m512 d = tk[0].d;
                {
                    const DecPair dp = decode_pair(p0 + 2 * ip, values_u8, m4b, hi_half, hi_nibble);
                    acc0.v0 = _mm512_fmadd_ps(_mm512_mul_ps(d, dp.ws), _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(seed, dp.wu, a)), acc0.v0);
                }
                if constexpr (R >= 2) {
                    const DecPair dp = decode_pair(p1 + 2 * ip, values_u8, m4b, hi_half, hi_nibble);
                    acc1.v0 = _mm512_fmadd_ps(_mm512_mul_ps(d, dp.ws), _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(seed, dp.wu, a)), acc1.v0);
                }
                if constexpr (R >= 3) {
                    const DecPair dp = decode_pair(p2 + 2 * ip, values_u8, m4b, hi_half, hi_nibble);
                    acc2.v0 = _mm512_fmadd_ps(_mm512_mul_ps(d, dp.ws), _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(seed, dp.wu, a)), acc2.v0);
                }
                if constexpr (R >= 4) {
                    const DecPair dp = decode_pair(p3 + 2 * ip, values_u8, m4b, hi_half, hi_nibble);
                    acc3.v0 = _mm512_fmadd_ps(_mm512_mul_ps(d, dp.ws), _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(seed, dp.wu, a)), acc3.v0);
                }
            } else {
                acc0.fma_pair(decode_pair(p0 + 2 * ip, values_u8, m4b, hi_half, hi_nibble), tk);
                if constexpr (R >= 2) acc1.fma_pair(decode_pair(p1 + 2 * ip, values_u8, m4b, hi_half, hi_nibble), tk);
                if constexpr (R >= 3) acc2.fma_pair(decode_pair(p2 + 2 * ip, values_u8, m4b, hi_half, hi_nibble), tk);
                if constexpr (R >= 4) acc3.fma_pair(decode_pair(p3 + 2 * ip, values_u8, m4b, hi_half, hi_nibble), tk);
            }
        }
        float res[R][kMaxT];
        acc0.store_hsum(res[0]);
        if constexpr (R >= 2) acc1.store_hsum(res[1]);
        if constexpr (R >= 3) acc2.store_hsum(res[2]);
        if constexpr (R >= 4) acc3.store_hsum(res[3]);
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < R; ++k) out[t][r + k] = res[k][t];
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    TokPair512* tb = tok_buf();
    prep_tokens<NT>(y, npairs, tb);
    // R rows a pass (4 for up to 4 tokens, else 2), prefetching 2*R rows ahead into L1.
    constexpr int R = NT <= 4 ? 4 : 2;
    const int n_main = ((r1 - r0) / R) * R;
    if (n_main > 0) down_rows_main<R, NT>(w0, row_bytes, npairs, tb, out, r0, r1);
    int r = r0 + n_main;
    float res[2][kMaxT];
    const auto row = [&](int i) { return (const block_mxfp4*) (w0 + (size_t) i * row_bytes); };
    for (; r + 2 <= r1; r += 2) {
        const block_mxfp4* w[2] = {row(r), row(r + 1)};
        rows_dot<2, NT>(w, npairs, tb, res);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res[0][t];
            out[t][r + 1] = res[1][t];
        }
    }
    if (r < r1) {
        const block_mxfp4* w[1] = {row(r)};
        rows_dot<1, NT>(w, npairs, tb, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t];
    }
}

// ---- sparse W_down over the column-major layout (mxfp4_permute_down_colmajor) ----
// A W_down [n_embd][n_ff] in groups of 32 columns, each n_embd * 17 bytes: the n_embd rows' E8M0 scales of the group's
// block, then its 32 columns of n_embd / 2 bytes. In column j, byte ch * 32 + k holds the 4-bit code of row ch * 64 + k
// (low nibble) and of row ch * 64 + 32 + k (high). A token's ReLU2 hidden values are mostly exact zeros, so the product
// reads only the columns some token in the batch needs, in FP32 (the h values are not quantized). A NaN h counts as
// nonzero, so it reaches the outputs as it would in the dense rows.
constexpr int kMaxGroups = kMaxN / 32;

inline __m512 decode_e8m0_half_16(const uint8_t* p) {
    const __m512i e = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) p));
    const __m512i normal = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
    const __mmask16 sub_m = _mm512_cmplt_epu32_mask(e, _mm512_set1_epi32(2));
    if (sub_m == 0) [[likely]] return _mm512_castsi512_ps(normal);
    const __m512i sub = _mm512_sllv_epi32(_mm512_set1_epi32(0x00200000), e);
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(normal, sub_m, sub));
}

template <int NT>
void sparse_down_128(const uint8_t* w, int n_embd, int n_ff, const float* const* ff, float* const* out,
                     int r0, int r1) {
    const int n_groups = n_ff / 32;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const __m512i values = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_mxfp4));
    const __m512i m4b = _mm512_set1_epi8(0x0f);
    const __m512 z = _mm512_setzero_ps();

    uint32_t masks[kMaxGroups];
    int active_cg[kMaxGroups];
    int n_active = 0;
    for (int cg = 0; cg < n_groups; ++cg) {
        uint32_t mask = 0;
        for (int t = 0; t < NT; ++t) {
            const float* fp = ff[t] + cg * 32;
            const uint32_t m0 = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(fp), z, _CMP_NEQ_UQ);
            const uint32_t m1 = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(fp + 16), z, _CMP_NEQ_UQ);
            mask |= m0 | (m1 << 16);
        }
        if (mask != 0) {
            masks[n_active] = mask;
            active_cg[n_active] = cg;
            ++n_active;
        }
    }

    constexpr int kPfAhead = 3;
    for (int r_base = r0; r_base < r1; r_base += 128) {
        const size_t ch0_byte = (size_t) (r_base >> 6) * 32u;
        __m512 acc[NT][8];
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < 8; ++k) acc[t][k] = z;

        const auto pf_group = [&](int idx) {
            const uint8_t* pg = w + (size_t) active_cg[idx] * group_bytes;
            _mm_prefetch((const char*) (pg + (size_t) r_base), _MM_HINT_T0);
            _mm_prefetch((const char*) (pg + (size_t) r_base + 64), _MM_HINT_T0);
            const uint8_t* pcols = pg + (size_t) n_embd + ch0_byte;
            uint32_t pm = masks[idx];
            while (pm) {
                const int pj = std::countr_zero(pm);
                pm &= pm - 1;
                _mm_prefetch((const char*) (pcols + (size_t) pj * col_stride), _MM_HINT_T0);
            }
        };
        const int prime = n_active < kPfAhead ? n_active : kPfAhead;
        for (int pi = 0; pi < prime; ++pi) pf_group(pi);

        for (int ai = 0; ai < n_active; ++ai) {
            if (ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
            const int cg = active_cg[ai];
            uint32_t mask = masks[ai];

            const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
            const uint8_t* cols = g_ptr + (size_t) n_embd + ch0_byte;
            __m512 g[NT][8];
            for (int t = 0; t < NT; ++t)
                for (int k = 0; k < 8; ++k) g[t][k] = z;

            while (mask) {
                const int j = std::countr_zero(mask);
                mask &= mask - 1;
                const __m512i q = _mm512_loadu_si512((const void*) (cols + (size_t) j * col_stride));
                const __m512i lo = _mm512_and_si512(q, m4b);
                const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(q, 4), m4b);
                const __m512i w_lo = _mm512_shuffle_epi8(values, lo);
                const __m512i w_hi = _mm512_shuffle_epi8(values, hi);

                const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_lo)));
                const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_lo, 1)));
                const __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_hi)));
                const __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_hi, 1)));
                const __m512 w4 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_lo, 2)));
                const __m512 w5 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_lo, 3)));
                const __m512 w6 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_hi, 2)));
                const __m512 w7 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_hi, 3)));

                const int col = cg * 32 + j;
                for (int t = 0; t < NT; ++t) {
                    const __m512 a = _mm512_set1_ps(ff[t][col]);
                    g[t][0] = _mm512_fmadd_ps(w0, a, g[t][0]);
                    g[t][1] = _mm512_fmadd_ps(w1, a, g[t][1]);
                    g[t][2] = _mm512_fmadd_ps(w2, a, g[t][2]);
                    g[t][3] = _mm512_fmadd_ps(w3, a, g[t][3]);
                    g[t][4] = _mm512_fmadd_ps(w4, a, g[t][4]);
                    g[t][5] = _mm512_fmadd_ps(w5, a, g[t][5]);
                    g[t][6] = _mm512_fmadd_ps(w6, a, g[t][6]);
                    g[t][7] = _mm512_fmadd_ps(w7, a, g[t][7]);
                }
            }

            const uint8_t* sc = g_ptr + (size_t) r_base;
            const __m512 s0 = decode_e8m0_half_16(sc + 0);
            const __m512 s1 = decode_e8m0_half_16(sc + 16);
            const __m512 s2 = decode_e8m0_half_16(sc + 32);
            const __m512 s3 = decode_e8m0_half_16(sc + 48);
            const __m512 s4 = decode_e8m0_half_16(sc + 64);
            const __m512 s5 = decode_e8m0_half_16(sc + 80);
            const __m512 s6 = decode_e8m0_half_16(sc + 96);
            const __m512 s7 = decode_e8m0_half_16(sc + 112);
            for (int t = 0; t < NT; ++t) {
                acc[t][0] = _mm512_fmadd_ps(g[t][0], s0, acc[t][0]);
                acc[t][1] = _mm512_fmadd_ps(g[t][1], s1, acc[t][1]);
                acc[t][2] = _mm512_fmadd_ps(g[t][2], s2, acc[t][2]);
                acc[t][3] = _mm512_fmadd_ps(g[t][3], s3, acc[t][3]);
                acc[t][4] = _mm512_fmadd_ps(g[t][4], s4, acc[t][4]);
                acc[t][5] = _mm512_fmadd_ps(g[t][5], s5, acc[t][5]);
                acc[t][6] = _mm512_fmadd_ps(g[t][6], s6, acc[t][6]);
                acc[t][7] = _mm512_fmadd_ps(g[t][7], s7, acc[t][7]);
            }
        }

        for (int t = 0; t < NT; ++t) {
            float* dst = out[t] + r_base;
            for (int k = 0; k < 8; ++k) _mm512_storeu_ps(dst + k * 16, acc[t][k]);
        }
    }
}

template <int NT>
void sparse_down_64(const uint8_t* w, int n_embd, int n_ff, const float* const* ff, float* const* out,
                    int r0, int r1) {
    const int n_groups = n_ff / 32;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const __m512i values = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_mxfp4));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m512 z = _mm512_setzero_ps();

    uint32_t masks[kMaxGroups];
    int active_cg[kMaxGroups];
    int n_active = 0;
    for (int cg = 0; cg < n_groups; ++cg) {
        uint32_t mask = 0;
        for (int t = 0; t < NT; ++t) {
            const float* fp = ff[t] + cg * 32;
            const uint32_t m0 = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(fp), z, _CMP_NEQ_UQ);
            const uint32_t m1 = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(fp + 16), z, _CMP_NEQ_UQ);
            mask |= m0 | (m1 << 16);
        }
        if (mask != 0) {
            masks[n_active] = mask;
            active_cg[n_active] = cg;
            ++n_active;
        }
    }

    constexpr int kPfAhead = 2;
    for (int r_base = r0; r_base < r1; r_base += 64) {
        const size_t ch_byte = (size_t) (r_base >> 6) * 32u;
        __m512 acc[NT][4];
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < 4; ++k) acc[t][k] = z;

        const auto pf_group = [&](int idx) {
            const uint8_t* pg = w + (size_t) active_cg[idx] * group_bytes;
            _mm_prefetch((const char*) (pg + (size_t) r_base), _MM_HINT_T0);
            const uint8_t* pcols = pg + (size_t) n_embd + ch_byte;
            uint32_t pm = masks[idx];
            while (pm) {
                const int pj = std::countr_zero(pm);
                pm &= pm - 1;
                _mm_prefetch((const char*) (pcols + (size_t) pj * col_stride), _MM_HINT_T0);
            }
        };
        const int prime = n_active < kPfAhead ? n_active : kPfAhead;
        for (int pi = 0; pi < prime; ++pi) pf_group(pi);

        for (int ai = 0; ai < n_active; ++ai) {
            if (ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
            const int cg = active_cg[ai];
            uint32_t mask = masks[ai];

            const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
            const uint8_t* cols = g_ptr + (size_t) n_embd + ch_byte;
            __m512 g[NT][4];
            for (int t = 0; t < NT; ++t)
                for (int k = 0; k < 4; ++k) g[t][k] = z;

            while (mask) {
                const int j = std::countr_zero(mask);
                mask &= mask - 1;
                const __m256i q = _mm256_loadu_si256((const __m256i*) (cols + (size_t) j * col_stride));
                const __m256i lo = _mm256_and_si256(q, m4b);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
                const __m512i codes = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                const __m512i w_i8 = _mm512_shuffle_epi8(values, codes);

                const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_i8)));
                const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_i8, 1)));
                const __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_i8, 2)));
                const __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_i8, 3)));

                const int col = cg * 32 + j;
                for (int t = 0; t < NT; ++t) {
                    const __m512 a = _mm512_set1_ps(ff[t][col]);
                    g[t][0] = _mm512_fmadd_ps(w0, a, g[t][0]);
                    g[t][1] = _mm512_fmadd_ps(w1, a, g[t][1]);
                    g[t][2] = _mm512_fmadd_ps(w2, a, g[t][2]);
                    g[t][3] = _mm512_fmadd_ps(w3, a, g[t][3]);
                }
            }

            const uint8_t* sc = g_ptr + (size_t) r_base;
            const __m512 s0 = decode_e8m0_half_16(sc + 0);
            const __m512 s1 = decode_e8m0_half_16(sc + 16);
            const __m512 s2 = decode_e8m0_half_16(sc + 32);
            const __m512 s3 = decode_e8m0_half_16(sc + 48);
            for (int t = 0; t < NT; ++t) {
                acc[t][0] = _mm512_fmadd_ps(g[t][0], s0, acc[t][0]);
                acc[t][1] = _mm512_fmadd_ps(g[t][1], s1, acc[t][1]);
                acc[t][2] = _mm512_fmadd_ps(g[t][2], s2, acc[t][2]);
                acc[t][3] = _mm512_fmadd_ps(g[t][3], s3, acc[t][3]);
            }
        }

        for (int t = 0; t < NT; ++t) {
            float* dst = out[t] + r_base;
            for (int k = 0; k < 4; ++k) _mm512_storeu_ps(dst + k * 16, acc[t][k]);
        }
    }
}

}  // namespace

bool mxfp4_512_fits(int n_embd, int n_ff) noexcept {
    return n_embd > 0 && n_ff > 0 && n_embd % (2 * QK_MXFP4) == 0 && n_ff % (2 * QK_MXFP4) == 0 && n_embd <= kMaxN &&
           n_ff <= kMaxN;
}

void mxfp4_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            default: gu_rows<8>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
        }
    }
}

void mxfp4_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, a, o, r0, r1); break;
            case 5: down_rows<5>(w, row_bytes, n, a, o, r0, r1); break;
            case 6: down_rows<6>(w, row_bytes, n, a, o, r0, r1); break;
            case 7: down_rows<7>(w, row_bytes, n, a, o, r0, r1); break;
            default: down_rows<8>(w, row_bytes, n, a, o, r0, r1); break;
        }
    }
}

void mxfp4_512_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    constexpr int kSparseMaxT = 6;
    const bool align128 = ((r1 - r0) % 128) == 0 && (r0 % 128) == 0;
    for (int t0 = 0; t0 < nt; t0 += kSparseMaxT) {
        const int k = nt - t0 < kSparseMaxT ? nt - t0 : kSparseMaxT;
        const float* const* f = ff + t0;
        float* const* o = out + t0;
        if (align128 && k == 1) {
            sparse_down_128<1>(w_colmajor, n_embd, n_ff, f, o, r0, r1);
        } else if (align128 && k == 2) {
            sparse_down_128<2>(w_colmajor, n_embd, n_ff, f, o, r0, r1);
        } else {
            switch (k) {
                case 1: sparse_down_64<1>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
                case 2: sparse_down_64<2>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
                case 3: sparse_down_64<3>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
                case 4: sparse_down_64<4>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
                case 5: sparse_down_64<5>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
                default: sparse_down_64<6>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
            }
        }
    }
}

}  // namespace basalt::kernels::cpu
