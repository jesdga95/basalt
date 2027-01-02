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

#include <bit>
#include <cmath>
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

// Magnitude lookup matching |kvalues_fp4[i]| so aw decodes directly from 4-bit codes without vpabsb.
static constexpr int8_t kabs_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12};

// Largest row the per-token activation buffer covers (values), and the tokens one pass takes.
constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

// Pre-unpacked Q8_0 activation pair for one NVFP4 block (64 weights = 2 Q8_0 blocks): 64 int8 activations in a,
// and expanded Q8_0 scales in d. Both follow the packed weights' low nibbles then high nibbles.
struct alignas(64) TokBlk {
    __m512i a;
    __m512 d;
};

TokBlk* tok_buf() {
    alignas(64) static thread_local TokBlk buf[kMaxT * kMaxN / 64];
    return buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

// One decoded weight block: |w| bytes, the 64-lane sign mask (code 8 has zero magnitude),
// and the 16-lane fp32 scale. Each half holds two dot-product lanes per sub-block, in sub-block order.
BASALT_FORCEINLINE void decode(const block_nvfp4* x, const __m512i abs_vals, const __m512i eight,
                               const __m512i lane, __m512i& aw, __mmask64& sm, __m512& ws) {
    const __m512i packed = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) x->qs));
    const __m512i both = _mm512_mask_srli_epi16(packed, 0xffff0000u, packed, 4);
    // The magnitude table repeats every 16 bytes. Bits above the low nibble cannot affect either lookup.
    aw = _mm512_permutexvar_epi8(both, abs_vals);
    sm = _mm512_test_epi8_mask(both, eight);
    const __m128 s = _mm_setr_ps(kLut.v[x->d[0] & 0x7F], kLut.v[x->d[1] & 0x7F], kLut.v[x->d[2] & 0x7F],
                                 kLut.v[x->d[3] & 0x7F]);
    ws = _mm512_permutexvar_ps(lane, _mm512_castps128_ps512(s));
}

// Pre-pack activations and scales per block: tb[ib * NT + t] so rows stream sequentially with aligned 512-bit loads.
template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int nb, TokBlk* tb) {
    for (int ib = 0; ib < nb; ++ib) {
        for (int t = 0; t < NT; ++t) {
            TokBlk& dst = tb[(size_t) ib * NT + t];
            dst.a = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) y[t][2 * ib].qs)),
                                       _mm256_loadu_si256((const __m256i*) y[t][2 * ib + 1].qs), 1);
            const __m256 d0 = _mm256_set1_ps(h2f(y[t][2 * ib].d));
            const __m256 d1 = _mm256_set1_ps(h2f(y[t][2 * ib + 1].d));
            // Match the low and high nibble halves in memory once per activation, not for each weight row.
            const __m512i order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
            dst.a = _mm512_permutexvar_epi64(order, dst.a);
            dst.d = _mm512_castpd_ps(_mm512_permutexvar_pd(order, _mm512_castps_pd(
                _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1))));
        }
    }
}

// Scalar-named per-row accumulators keep ZMM accumulators in registers instead of spilling an indexed __m512 array.
struct RowAcc {
    __m512 v0 = _mm512_setzero_ps();
    __m512 v1 = _mm512_setzero_ps();
    __m512 v2 = _mm512_setzero_ps();
    __m512 v3 = _mm512_setzero_ps();
    __m512 v4 = _mm512_setzero_ps();
    __m512 v5 = _mm512_setzero_ps();
    __m512 v6 = _mm512_setzero_ps();
    __m512 v7 = _mm512_setzero_ps();
};

BASALT_FORCEINLINE void fma_tok(__m512& acc, __m512i a, __m512 d, __m512i aw, __mmask64 sm, __m512 ws, __m512i zero) {
    const __m512i sa = _mm512_mask_sub_epi8(a, sm, zero, a);
    const __m512i p = _mm512_dpbusd_epi32(zero, aw, sa);
    acc = _mm512_fmadd_ps(_mm512_mul_ps(d, ws), _mm512_cvtepi32_ps(p), acc);
}

// Undo prep_tokens' lane permutation before the horizontal sum to preserve the reference rounding.
BASALT_FORCEINLINE float reduce_packed(__m512 acc) {
    const __m512i order = _mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7);
    return _mm512_reduce_add_ps(_mm512_castpd_ps(_mm512_permutexvar_pd(order, _mm512_castps_pd(acc))));
}

template <int NT>
BASALT_FORCEINLINE void reduce_row(const RowAcc& acc, float* out_t) {
    if constexpr (NT >= 1) out_t[0] = reduce_packed(acc.v0);
    if constexpr (NT >= 2) out_t[1] = reduce_packed(acc.v1);
    if constexpr (NT >= 3) out_t[2] = reduce_packed(acc.v2);
    if constexpr (NT >= 4) out_t[3] = reduce_packed(acc.v3);
    if constexpr (NT >= 5) out_t[4] = reduce_packed(acc.v4);
    if constexpr (NT >= 6) out_t[5] = reduce_packed(acc.v5);
    if constexpr (NT >= 7) out_t[6] = reduce_packed(acc.v6);
    if constexpr (NT >= 8) out_t[7] = reduce_packed(acc.v7);
}

// R rows (each its own block pointer) against NT tokens: res[k][t].
template <int R, int NT>
inline void rows_dot(const block_nvfp4* const* w, int nb, const TokBlk* tb, float (*res)[kMaxT]) {
    const __m512i abs_vals = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kabs_fp4));
    const __m512i eight = _mm512_set1_epi8(8);
    const __m512i lane = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3);
    const __m512i zero = _mm512_setzero_si512();

    static_assert(R == 1 || R == 2);
    if constexpr (R == 2) {
        RowAcc r0, r1;
        const block_nvfp4 *w0 = w[0], *w1 = w[1];
        for (int ib = 0; ib < nb; ++ib) {
            const TokBlk* tk = tb + (size_t) ib * NT;
            __m512i aw0, aw1;
            __mmask64 sm0, sm1;
            __m512 ws0, ws1;
            decode(w0 + ib, abs_vals, eight, lane, aw0, sm0, ws0);
            decode(w1 + ib, abs_vals, eight, lane, aw1, sm1, ws1);
            auto do_pair = [&](__m512& c0, __m512& c1, int t) {
                const __m512i a = _mm512_load_si512(&tk[t].a);
                const __m512 d = _mm512_load_ps(&tk[t].d);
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
        RowAcc r0;
        const block_nvfp4* w0 = w[0];
        for (int ib = 0; ib < nb; ++ib) {
            const TokBlk* tk = tb + (size_t) ib * NT;
            __m512i aw;
            __mmask64 sm;
            __m512 ws;
            decode(w0 + ib, abs_vals, eight, lane, aw, sm, ws);
            if constexpr (NT >= 1) fma_tok(r0.v0, _mm512_load_si512(&tk[0].a), _mm512_load_ps(&tk[0].d), aw, sm, ws, zero);
            if constexpr (NT >= 2) fma_tok(r0.v1, _mm512_load_si512(&tk[1].a), _mm512_load_ps(&tk[1].d), aw, sm, ws, zero);
            if constexpr (NT >= 3) fma_tok(r0.v2, _mm512_load_si512(&tk[2].a), _mm512_load_ps(&tk[2].d), aw, sm, ws, zero);
            if constexpr (NT >= 4) fma_tok(r0.v3, _mm512_load_si512(&tk[3].a), _mm512_load_ps(&tk[3].d), aw, sm, ws, zero);
            if constexpr (NT >= 5) fma_tok(r0.v4, _mm512_load_si512(&tk[4].a), _mm512_load_ps(&tk[4].d), aw, sm, ws, zero);
            if constexpr (NT >= 6) fma_tok(r0.v5, _mm512_load_si512(&tk[5].a), _mm512_load_ps(&tk[5].d), aw, sm, ws, zero);
            if constexpr (NT >= 7) fma_tok(r0.v6, _mm512_load_si512(&tk[6].a), _mm512_load_ps(&tk[6].d), aw, sm, ws, zero);
            if constexpr (NT >= 8) fma_tok(r0.v7, _mm512_load_si512(&tk[7].a), _mm512_load_ps(&tk[7].d), aw, sm, ws, zero);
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
