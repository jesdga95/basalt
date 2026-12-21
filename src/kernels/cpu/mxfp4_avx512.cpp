// src/kernels/cpu/mxfp4_avx512.cpp - MXFP4 expert rows against Q8_0 activations, several tokens at once, in 512-bit
// lanes (AVX-512 VNNI).
//
// Each pair of block_mxfp4 (64 values = 2 Q8_0 blocks) is decoded once into one 512-bit vector for all NT tokens;
// every token applies the sign mask with a masked subtraction (`_mm512_mask_sub_epi8`) and accumulates both 32-value
// blocks with one `vpdpbusd` and one `vfmadd231ps`.  Low 256 bits hold ggml's `accum1`, high 256 bits hold `accum2`,
// and the final reduction folds them with the same `hsum_float_8(accum1 + accum2)` as `ggml_vec_dot_mxfp4_q8_0`,
// so every output float is bitwise identical to ggml's single-token dot.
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

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

// Pre-packed Q8_0 pair for 64 values (2 block_q8_0) per token: low 256 bits = block 2*ip, high 256 bits = 2*ip + 1.
struct alignas(64) TokPair512 {
    __m512i a;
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

// One decoded pair of block_mxfp4 (64 values): sign mask, |w| bytes in [0..12], and 16-lane E8M0 half-scales.
inline void decode_pair(const block_mxfp4* x, const __m512i magnitudes, __mmask64& negative, __m512i& aw, __m512& ws) {
    const __m128i q0 = _mm_loadu_si128((const __m128i*) x[0].qs);
    const __m128i q1 = _mm_loadu_si128((const __m128i*) x[1].qs);
    const __m256i q = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
    // Duplicate each block, extracting its high nibbles in every other 128-bit lane: [lo0 | hi0 | lo1 | hi1].
    const __m512i q512 = _mm512_castsi256_si512(q);
    const __m512i repeated = _mm512_shuffle_i64x2(q512, q512, _MM_SHUFFLE(1, 1, 0, 0));
    const __m512i nibbles = _mm512_mask_srli_epi16(repeated, 0xff00ff00u, repeated, 4);
    const __m512i codes = _mm512_and_si512(nibbles, _mm512_set1_epi8(15));
    // Codes 8..15 are the negative half; the sign of code 8 (-0) is immaterial because its magnitude is zero.
    negative = _mm512_test_epi8_mask(nibbles, _mm512_set1_epi8(8));
    aw = _mm512_shuffle_epi8(magnitudes, codes);
    const __m256 s0 = _mm256_set1_ps(kE8m0Lut.v[x[0].e]);
    const __m256 s1 = _mm256_set1_ps(kE8m0Lut.v[x[1].e]);
    ws = _mm512_insertf32x8(_mm512_castps256_ps512(s0), s1, 1);
}

template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int npairs, TokPair512* tb) {
    for (int ip = 0; ip < npairs; ++ip) {
        for (int t = 0; t < NT; ++t) {
            TokPair512& dst = tb[(size_t) ip * NT + t];
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 0].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 1].qs);
            dst.a = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
            const __m256 d0 = _mm256_set1_ps(h2f(y[t][2 * ip + 0].d));
            const __m256 d1 = _mm256_set1_ps(h2f(y[t][2 * ip + 1].d));
            dst.d = _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1);
        }
    }
}

// R rows against NT tokens: res[k][t]. R * NT <= 16 keeps every accumulator in a ZMM register (2 rows x 8 tokens, or
// 4 rows x 4 tokens: each token pair loaded once for 4 rows).  `pf` (PF): R rows to prefetch into L1 alongside, the next
// rows' pair at the same offset (its last byte, so every cache line of theirs is touched once a pair or more).
template <int R, int NT, bool PF = false>
inline void rows_dot(const block_mxfp4* const* w, int npairs, const TokPair512* tb, float (*res)[kMaxT],
                     const block_mxfp4* const* pf = nullptr) {
    static_assert(R * NT <= 16, "the accumulators fit the 32 ZMM registers with the decoded rows");
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m512i magnitudes = _mm512_broadcast_i32x4(_mm_abs_epi8(values));
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm512_setzero_ps();

    for (int ip = 0; ip < npairs; ++ip) {
        if constexpr (PF)
            for (int k = 0; k < R; ++k) _mm_prefetch((const char*) (pf[k] + 2 * ip) + 2 * sizeof(block_mxfp4) - 1, _MM_HINT_T0);
        __mmask64 negative[R];
        __m512i aw[R];
        __m512 ws[R];
        for (int k = 0; k < R; ++k) decode_pair(w[k] + 2 * ip, magnitudes, negative[k], aw[k], ws[k]);
        const TokPair512* tk = tb + (size_t) ip * NT;
        for (int t = 0; t < NT; ++t) {
            const __m512i a = tk[t].a;
            const __m512 d = tk[t].d;
            for (int k = 0; k < R; ++k) {
                const __m512i sa = _mm512_mask_sub_epi8(a, negative[k], zero, a);
                const __m512i p = _mm512_dpbusd_epi32(zero, aw[k], sa);
                acc[k][t] = _mm512_fmadd_ps(_mm512_mul_ps(d, ws[k]), _mm512_cvtepi32_ps(p), acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t)
            res[k][t] = hsum8(_mm256_add_ps(_mm512_castps512_ps256(acc[k][t]), _mm512_extractf32x8_ps(acc[k][t], 1)));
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

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    TokPair512* tb = tok_buf();
    prep_tokens<NT>(y, npairs, tb);
    // R rows a pass (4 for up to 4 tokens, else 2), the next pass's rows prefetched (the last pass's re-touch its own)
    constexpr int R = NT <= 4 ? 4 : 2;
    const auto row = [&](int i) { return (const block_mxfp4*) (w0 + (size_t) i * row_bytes); };
    float res[R][kMaxT];
    int r = r0;
    for (; r + R <= r1; r += R) {
        const block_mxfp4* w[R];
        const block_mxfp4* pf[R];
        for (int k = 0; k < R; ++k) {
            w[k] = row(r + k);
            pf[k] = row(r + R + k < r1 ? r + R + k : r1 - 1);
        }
        rows_dot<R, NT, true>(w, npairs, tb, res, pf);
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < R; ++k) out[t][r + k] = res[k][t];
    }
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
