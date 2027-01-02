// src/kernels/cpu/nvfp4_avx512.cpp - NVFP4 expert rows against Q8_0 activations, several tokens at once.
//
// The ggml dot (ggml_vec_dot_nvfp4_q8_0, AVX-512 branch) is single-token: every token re-decodes the codes and
// rebuilds the scales.  Here a block's biased unsigned codes (w + 12 in [0..24]) and SIMD-decoded UE4M3 scales
// are decoded once and every token applies them with a single VNNI `vpdpbusd` seeded by `-12 * sum4(a)` (no
// per-token masked negate).  Per token and row the arithmetic is the ggml dot's: the same int32 sums per 4 bytes,
// the same per-lane fp32 products d_y * scale, the same fused accumulation across blocks and the same final
// reduction, so results are bitwise equal.
#include "basalt/kernels/cpu/nvfp4_avx512.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

// Biased unsigned FP4 values (w + 12 in [0, 24]) avoid per-(row, token) masked negate and sign masks.
// Worst-case pair sum is 2 * 24 * 128 = 6144 < INT16_MAX, so vpdpbusd(s, w + 12, a) with s = -12 * sum4(a)
// matches the exact int32 sub-block sums bit-for-bit even at a = -128.
static constexpr uint8_t kBiasedFp4[16] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

// Largest row the per-token activation buffer covers (values), and the tokens one pass takes.
constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

// Pre-unpacked Q8_0 activation pair for one NVFP4 block (64 weights = 2 Q8_0 blocks): 64 int8 activations in a,
// precomputed bias seed s = -12 * sum4(a) per int32 lane, and expanded Q8_0 scales in d.
struct alignas(64) TokBlk {
    __m512i a;
    __m512i s;
    __m512 d;
};

TokBlk* tok_buf() {
    alignas(64) static thread_local TokBlk buf[kMaxT * kMaxN / 64];
    return buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

// Decode four 7-bit UE4M3 scale bytes into fp32 in pure SIMD, bit-for-bit identical to ggml's nvfp4_scale:
// x == 0 or 0x7F -> 0.0f; e == 0 (1..7) -> m * (1/1024); else ((e + 119) << 23) | (m << 20) == (x << 20) + (119 << 23).
inline __m128 decode_ue4m3_4(const uint8_t* dp) {
    uint32_t d4;
    std::memcpy(&d4, dp, 4);
    const __m128i u = _mm_and_si128(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) d4)), _mm_set1_epi32(0x7F));
    const __mmask8 is_sub = _mm_cmplt_epu32_mask(u, _mm_set1_epi32(8));
    const __mmask8 is_nan = _mm_cmpeq_epi32_mask(u, _mm_set1_epi32(0x7F));
    const __m128 normal = _mm_castsi128_ps(_mm_add_epi32(_mm_slli_epi32(u, 20), _mm_set1_epi32(119 << 23)));
    const __m128 sub = _mm_mul_ps(_mm_cvtepi32_ps(u), _mm_set1_ps(1.0f / 1024.0f));
    return _mm_maskz_mov_ps((__mmask8) (~is_nan), _mm_mask_mov_ps(normal, is_sub, sub));
}

// One decoded weight block: biased unsigned (w + 12) bytes and the 16-lane fp32 scale.
// Each half holds two dot-product lanes per sub-block, in sub-block order.
inline void decode(const block_nvfp4* x, const __m512i biased_vals, const __m512i lane, __m512i& bw, __m512& ws) {
    const __m512i packed = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) x->qs));
    const __m512i both = _mm512_mask_srli_epi16(packed, 0xffff0000u, packed, 4);
    // The biased table repeats every 16 bytes. Bits above the low nibble cannot affect the lookup.
    bw = _mm512_permutexvar_epi8(both, biased_vals);
    ws = _mm512_permutexvar_ps(lane, _mm512_castps128_ps512(decode_ue4m3_4(x->d)));
}

// Pre-pack activations and scales per block: tb[ib * NT + t] so rows stream sequentially with aligned 512-bit loads.
template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int nb, TokBlk* tb) {
    const __m512i bias12 = _mm512_set1_epi8(12);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
    for (int ib = 0; ib < nb; ++ib) {
        for (int t = 0; t < NT; ++t) {
            TokBlk& dst = tb[(size_t) ib * NT + t];
            const __m512i raw_a = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) y[t][2 * ib].qs)),
                                                     _mm256_loadu_si256((const __m256i*) y[t][2 * ib + 1].qs), 1);
            const __m256 d0 = _mm256_set1_ps(h2f(y[t][2 * ib].d));
            const __m256 d1 = _mm256_set1_ps(h2f(y[t][2 * ib + 1].d));
            // Match the low and high nibble halves in memory once per activation, not for each weight row.
            dst.a = _mm512_permutexvar_epi64(order, raw_a);
            dst.s = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, bias12, dst.a));
            dst.d = _mm512_castpd_ps(_mm512_permutexvar_pd(order, _mm512_castps_pd(
                _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1))));
        }
    }
}

// R rows (each its own block pointer) against NT tokens: res[k][t].
template <int R, int NT>
inline void rows_dot(const block_nvfp4* const* w, int nb, const TokBlk* tb, float (*res)[kMaxT]) {
    const __m512i biased_vals = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kBiasedFp4));
    const __m512i lane = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3);
    __m512 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm512_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        __m512i bw[R];
        __m512 ws[R];
        for (int k = 0; k < R; ++k) decode(w[k] + ib, biased_vals, lane, bw[k], ws[k]);
        const TokBlk* tk = tb + (size_t) ib * NT;
        for (int t = 0; t < NT; ++t) {
            const __m512i a = _mm512_load_si512(&tk[t].a);
            const __m512i s = _mm512_load_si512(&tk[t].s);
            const __m512 d = _mm512_load_ps(&tk[t].d);
            for (int k = 0; k < R; ++k) {
                const __m512i p = _mm512_dpbusd_epi32(s, bw[k], a);
                acc[k][t] = _mm512_fmadd_ps(_mm512_mul_ps(d, ws[k]), _mm512_cvtepi32_ps(p), acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) {
            // Restore the original lane order before the horizontal sum for an identical reduction.
            const __m512i order = _mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7);
            const __m512 v = _mm512_castpd_ps(_mm512_permutexvar_pd(order, _mm512_castps_pd(acc[k][t])));
            res[k][t] = _mm512_reduce_add_ps(v);
        }
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
             const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    TokBlk* tb = tok_buf();
    prep_tokens<NT>(y, nb, tb);
    float res[2][kMaxT];
    for (int r = r0; r < r1; ++r) {
        const block_nvfp4* w[2] = {(const block_nvfp4*) (blob + (size_t) r * gu_row),
                                   (const block_nvfp4*) (blob + up_off + (size_t) r * gu_row)};
        rows_dot<2, NT>(w, nb, tb, res);
        for (int t = 0; t < NT; ++t) {
            ff[t][r] = swiglu(glu, res[0][t] * sg, res[1][t] * su);
        }
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, float sd, const void* const* act, float* const* out, int r0,
               int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    TokBlk* tb = tok_buf();
    prep_tokens<NT>(y, nb, tb);
    float res[2][kMaxT];
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
        const block_nvfp4* w[2] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes),
                                   (const block_nvfp4*) (w0 + (size_t) (r + 1) * row_bytes)};
        rows_dot<2, NT>(w, nb, tb, res);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res[0][t] * sd;
            out[t][r + 1] = res[1][t] * sd;
        }
    }
    if (r < r1) {
        const block_nvfp4* w[1] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes)};
        rows_dot<1, NT>(w, nb, tb, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t] * sd;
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
