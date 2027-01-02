// src/kernels/cpu/kq_avx512.cpp - Q2_K, Q3_K, Q4_K, Q5_K, Q6_K and IQ4_XS expert rows in 512-bit lanes, several tokens at
// once.
//
// A 256-value block is four 64-value chunks.  A chunk's codes and scales are decoded once and every token applies
// them with one `maddubs` and one `vpdpwssd` (Q3_K and Q6_K fold their -4/-32 zero-point bias in exact int16 via
// precomputed activation pair sums, while IQ4_XS uses a masked subtract); Q2_K's scale fits its code's
// byte, so a token there is one `vpdpbusd`.  Rows go in pairs: both rows' sums fold into one register, a row a half, so a
// pair shares its float steps.  The integer sums are exact and folded to ggml's eight int32 lanes, and each row and token
// keeps ggml's order of float operations, so every result is bit for bit ggml's single-token dot (ggml_cpu_dots.c),
// whatever the number of rows and tokens in the call.
#include "basalt/kernels/cpu/kq_avx512.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cstring>

namespace basalt::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
// the fp16 at byte `at` of a block (d and dmin sit side by side, in a union C++ cannot name on every compiler)
template <typename Block>
inline float half_at(const Block& x, size_t at) {
    uint16_t h;
    std::memcpy(&h, (const uint8_t*) &x + at, 2);
    return h2f(h);
}
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

// software prefetch distance in bytes: the rows are streamed from DRAM, so ask for them a few blocks ahead
constexpr int kPrefetchAhead = 2048;
constexpr int kMaxT = 8;

inline float hsum8(__m256 x) {
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

inline __m512i halves8(int lo, int hi) {
    return _mm512_inserti64x4(_mm512_set1_epi8((char) lo), _mm256_set1_epi8((char) hi), 1);
}
inline __m512i halves64(int lo, int hi) { return _mm512_inserti64x4(_mm512_set1_epi64(lo), _mm256_set1_epi64x(hi), 1); }
inline __m512i load_twice(const uint8_t* p) { return _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) p)); }

// chunk J's int16 scale lanes from the block's int16 scales: one scale per 32 values (8 a block) or per 16 (16 a block)
template <int J>
inline __m512i chunk_scales8(__m128i scales) {
    const __m512i idx = _mm512_inserti64x4(_mm512_set1_epi16(2 * J), _mm256_set1_epi16(2 * J + 1), 1);
    return _mm512_permutexvar_epi16(idx, _mm512_castsi128_si512(scales));
}
template <int J>
inline __m512i chunk_scales16(__m256i scales) {
    constexpr short a = 4 * J, b = a + 1, c = a + 2, d = a + 3;
    const __m512i idx = _mm512_set_epi16(d, d, d, d, d, d, d, d, c, c, c, c, c, c, c, c, b, b, b, b, b, b, b, b,
                                         a, a, a, a, a, a, a, a);
    return _mm512_permutexvar_epi16(idx, _mm512_castsi256_si512(scales));
}

// |value| of a signed IQ4_XS code by its low four bits, for `vpermb`: the top four bits need no mask since `vpermb`
// ignores the top two and the 16-entry table repeats across all 64 bytes.
struct AbsLuts {
    alignas(64) uint8_t nl[64];
    constexpr AbsLuts() : nl{} {
        constexpr int values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};   // kvalues_iq4nl
        for (int i = 0; i < 64; ++i) {
            const int c = values[i & 15];
            nl[i] = (uint8_t) (c < 0 ? -c : c);
        }
    }
};
constexpr AbsLuts kAbs{};

inline __m512i lookup(const uint8_t* lut, __m512i code) {
    return _mm512_permutexvar_epi8(code, _mm512_load_si512((const void*) lut));
}
// `a` where the mask bit is set, else `b`
inline __m512i select_bits(int mask, __m512i a, __m512i b) {
    return _mm512_ternarylogic_epi64(_mm512_set1_epi8((char) mask), a, b, 0xCA);
}

// Q4_K and Q5_K pack eight 6-bit scales and eight 6-bit mins in 12 bytes
inline void scales_mins6(const uint8_t* s, __m128i& scales, __m128i& mins) {
    const uint32_t a = u32(s), b = u32(s + 4), c = u32(s + 8);
    const uint32_t m2 = 0x03030303u, m4 = 0x0f0f0f0fu, m6 = 0x3f3f3f3fu;
    const uint64_t sc = (uint64_t) (a & m6) | ((uint64_t) ((c & m4) | (((a >> 6) & m2) << 4)) << 32);
    const uint64_t mn = (uint64_t) (b & m6) | ((uint64_t) (((c >> 4) & m4) | (((b >> 6) & m2) << 4)) << 32);
    scales = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long) sc));
    mins = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long) mn));
}

// ---- per format: a block's scales, then a 64-value chunk's code magnitudes, sign mask (signed formats) and scale lanes
template <int TY> struct Fmt;

template <> struct Fmt<GGML_TYPE_Q2_K> {
    using Block = block_q2_K;
    static constexpr bool is_signed = false;
    static constexpr int bias = 0;
    __m256i scales, mins;
    float d, dmin;
    explicit Fmt(const Block& x) : d(half_at(x, sizeof(Block) - 4)), dmin(half_at(x, sizeof(Block) - 2)) {
        const __m128i m4 = _mm_set1_epi8(0xF), v = _mm_loadu_si128((const __m128i*) x.scales);
        scales = _mm256_cvtepu8_epi16(_mm_and_si128(v, m4));
        mins = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(v, 4), m4));
    }
    // g is code * scale: at most 3 * 15 a byte, so the 16-bit product carries nothing between its two codes
    template <int J>
    void chunk(const Block& x, __m512i& g, __mmask64&, __m512i&) const {
        constexpr int s = 4 * (J & 1);
        const __m512i c = _mm512_and_si512(_mm512_srlv_epi64(load_twice(x.qs + 32 * (J >> 1)), halves64(s, s + 2)), _mm512_set1_epi8(3));
        g = _mm512_mullo_epi16(c, chunk_scales16<J>(scales));
    }
};

template <> struct Fmt<GGML_TYPE_Q3_K> {
    using Block = block_q3_K;
    static constexpr bool is_signed = false;
    static constexpr int bias = 4;
    __m256i scales;
    float d;
    explicit Fmt(const Block& x) : d(h2f(x.d)) {
        const uint32_t a = u32(x.scales), b = u32(x.scales + 4), c = u32(x.scales + 8);
        const uint32_t m2 = 0x03030303u, m4 = 0x0f0f0f0fu;
        const __m128i v = _mm_set_epi32((int) (((b >> 4) & m4) | (((c >> 6) & m2) << 4)), (int) (((a >> 4) & m4) | (((c >> 4) & m2) << 4)),
                                        (int) ((b & m4) | (((c >> 2) & m2) << 4)), (int) ((a & m4) | ((c & m2) << 4)));
        scales = _mm256_cvtepi8_epi16(_mm_sub_epi8(v, _mm_set1_epi8(32)));
    }
    template <int J>
    void chunk(const Block& x, __m512i& g, __mmask64&, __m512i& sc) const {
        constexpr int s = 4 * (J & 1);
        const __m512i lo = _mm512_srlv_epi64(load_twice(x.qs + 32 * (J >> 1)), halves64(s, s + 2));
        const __m512i hi = _mm512_rorv_epi64(load_twice(x.hmask), halves64((2 * J + 62) & 63, (2 * J + 63) & 63));   // to bit 2
        g = _mm512_and_si512(select_bits(3, lo, hi), _mm512_set1_epi8(7));
        sc = chunk_scales16<J>(scales);
    }
};

template <> struct Fmt<GGML_TYPE_Q4_K> {
    using Block = block_q4_K;
    static constexpr bool is_signed = false;
    static constexpr int bias = 0;
    __m128i scales, mins;
    float d, dmin;
    explicit Fmt(const Block& x) : d(half_at(x, 0)), dmin(half_at(x, 2)) { scales_mins6(x.scales, scales, mins); }
    template <int J>
    void chunk(const Block& x, __m512i& g, __mmask64&, __m512i& sc) const {
        g = _mm512_and_si512(_mm512_srlv_epi64(load_twice(x.qs + 32 * J), halves64(0, 4)), _mm512_set1_epi8(0xF));
        sc = chunk_scales8<J>(scales);
    }
};

template <> struct Fmt<GGML_TYPE_Q5_K> {
    using Block = block_q5_K;
    static constexpr bool is_signed = false;
    static constexpr int bias = 0;
    __m128i scales, mins;
    float d, dmin;
    explicit Fmt(const Block& x) : d(half_at(x, 0)), dmin(half_at(x, 2)) { scales_mins6(x.scales, scales, mins); }
    template <int J>
    void chunk(const Block& x, __m512i& g, __mmask64&, __m512i& sc) const {
        const __m512i lo = _mm512_and_si512(_mm512_srlv_epi64(load_twice(x.qs + 32 * J), halves64(0, 4)), _mm512_set1_epi8(0xF));
        const __mmask64 hi = _mm512_test_epi8_mask(load_twice(x.qh), halves8(1 << (2 * J), 2 << (2 * J)));
        g = _mm512_mask_add_epi8(lo, hi, lo, _mm512_set1_epi8(16));
        sc = chunk_scales8<J>(scales);
    }
};

template <> struct Fmt<GGML_TYPE_Q6_K> {
    using Block = block_q6_K;
    static constexpr bool is_signed = false;
    static constexpr int bias = 32;
    __m256i scales;
    float d;
    explicit Fmt(const Block& x) : scales(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) x.scales))), d(h2f(x.d)) {}
    template <int J>
    void chunk(const Block& x, __m512i& g, __mmask64&, __m512i& sc) const {
        constexpr int half = J >> 1, s = 4 * (J & 1);
        const __m512i lo = _mm512_srli_epi16(_mm512_loadu_si512((const void*) (x.ql + 64 * half)), s);
        const __m512i hi = _mm512_rorv_epi64(load_twice(x.qh + 32 * half), halves64((s + 60) & 63, (s + 62) & 63));   // to bits 4, 5
        g = _mm512_and_si512(select_bits(0xF, lo, hi), _mm512_set1_epi8(0x3F));
        sc = chunk_scales16<J>(scales);
    }
};

template <> struct Fmt<GGML_TYPE_IQ4_XS> {
    using Block = block_iq4_xs;
    static constexpr bool is_signed = true;
    static constexpr int bias = 0;
    __m128i scales;
    float d;
    explicit Fmt(const Block& x) : d(h2f(x.d)) {
        const uint64_t s = _pdep_u64(u32(x.scales_l), 0x0f0f0f0f0f0f0f0full) | _pdep_u64(x.scales_h, 0x3030303030303030ull);
        scales = _mm_sub_epi16(_mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long) s)), _mm_set1_epi16(32));
    }
    template <int J>
    void chunk(const Block& x, __m512i& g, __mmask64& m, __m512i& sc) const {
        // 16 code bytes hold 32 values, the low nibbles first
        const __m512i q = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 1, 0, 1, 2, 3, 2, 3),
                                                   _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) (x.qs + 32 * J))));
        const __m512i c = _mm512_srlv_epi64(q, _mm512_setr_epi64(0, 0, 4, 4, 0, 0, 4, 4));
        g = lookup(kAbs.nl, c);
        m = _mm512_testn_epi8_mask(c, _mm512_set1_epi8(8));   // the lower eight values are the negative ones
        sc = chunk_scales8<J>(scales);
    }
};

// the blocks of the widest activation native_fmt accepts
constexpr size_t kMaxBlocks = (kNativeActBytes > kNativeHBytes ? kNativeActBytes : kNativeHBytes) / sizeof(block_q8_K);

// Q4_K and Q5_K weigh the activation's sums of 32: eight int16 per block and token, summed once per call.  A fixed buffer
// per worker thread: a library container instantiated in this file could be linked into code older CPUs run.
struct Sums32 {
    const __m128i* p[kMaxT];
    Sums32(const block_q8_K* const* y, int nt, int nb) {
        alignas(64) static thread_local int16_t buf[kMaxT][8 * kMaxBlocks];
        for (int t = 0; t < nt; ++t) {
            p[t] = (const __m128i*) buf[t];
            for (int i = 0; i < nb; ++i) {
                const __m256i b = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                _mm_store_si128((__m128i*) (buf[t] + 8 * i), _mm_hadd_epi16(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1)));
            }
        }
    }
};

// Q3_K (-4) and Q6_K (-32) fold their zero-point bias via precomputed int16 pair sums
// B * (y[2j] + y[2j+1]): exact in int16 (max |maddubs| = 2 * 63 * 128 = 16128 < 32767,
// and (q - B) * y pair sums stay in [-8192, 8192]), zero overflow even at y = -128.
struct BiasPairs {
    const __m512i* p[kMaxT];
    BiasPairs(const block_q8_K* const* y, int nt, int nb, int bias) {
        alignas(64) static thread_local __m512i buf[kMaxT][4 * kMaxBlocks];
        if (nt <= 0) return;
        const __m512i bv = _mm512_set1_epi8((char) bias);
        for (int t = 0; t < nt; ++t) {
            p[t] = buf[t];
            for (int i = 0; i < nb; ++i) {
                for (int j = 0; j < 4; ++j) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    buf[t][4 * i + j] = _mm512_maddubs_epi16(bv, yv);
                }
            }
        }
    }
};

constexpr bool has_mins8(int type) { return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K; }

// chunk J of the row pair's blocks against every token
template <int TY, int J, int NT>
inline void chunk_dot(const Fmt<TY>* const* f, const typename Fmt<TY>::Block* const* x, const block_q8_K* const* y,
                      const BiasPairs* bp, int i, __m512i (*sum)[NT]) {
    const __m512i zero = _mm512_setzero_si512();
    __m512i g[2], sc[2] = {zero, zero};
    __mmask64 m[2] = {};
    for (int k = 0; k < 2; ++k) f[k]->template chunk<J>(x[k][i], g[k], m[k], sc[k]);
    for (int t = 0; t < NT; ++t) {
        const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * J));
        for (int k = 0; k < 2; ++k) {
            if constexpr (TY == GGML_TYPE_Q2_K) {
                sum[k][t] = _mm512_dpbusd_epi32(sum[k][t], g[k], yv);
            } else if constexpr (Fmt<TY>::bias != 0) {
                const __m512i p16 = _mm512_sub_epi16(_mm512_maddubs_epi16(g[k], yv), bp->p[t][4 * i + J]);
                sum[k][t] = _mm512_dpwssd_epi32(sum[k][t], p16, sc[k]);
            } else {
                const __m512i ys = Fmt<TY>::is_signed ? _mm512_mask_sub_epi8(yv, m[k], zero, yv) : yv;
                sum[k][t] = _mm512_dpwssd_epi32(sum[k][t], _mm512_maddubs_epi16(g[k], ys), sc[k]);
            }
        }
    }
}

inline __m512 pair_ps(float a, float b) { return _mm512_insertf32x8(_mm512_set1_ps(a), _mm256_set1_ps(b), 1); }

// two rows against NT tokens: res[k][t]
template <int TY, int NT>
inline void pair_dot(const uint8_t* w0, const uint8_t* w1, int nb, const block_q8_K* const* y, const Sums32* bs,
                     const BiasPairs* bp, float (*res)[kMaxT]) {
    using Block = typename Fmt<TY>::Block;
    const Block* x[2] = {(const Block*) w0, (const Block*) w1};
    __m512 acc[NT];                 // row 0 on lanes 0..7, row 1 on lanes 8..15
    __m256 accm[NT];                // Q4_K's mins: row 0 on lanes 0..3, row 1 on lanes 4..7
    float summs[2][NT] = {};        // Q5_K's mins
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm512_setzero_ps();
        accm[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        for (int k = 0; k < 2; ++k)
            for (size_t o = 0; o < sizeof(Block); o += 64) _mm_prefetch((const char*) (x[k] + i) + kPrefetchAhead + o, _MM_HINT_T0);
        const Fmt<TY> f0(x[0][i]), f1(x[1][i]);
        const Fmt<TY>* const f[2] = {&f0, &f1};
        __m512i sum[2][NT];
        for (int t = 0; t < NT; ++t) sum[0][t] = sum[1][t] = _mm512_setzero_si512();
        chunk_dot<TY, 0, NT>(f, x, y, bp, i, sum);
        chunk_dot<TY, 1, NT>(f, x, y, bp, i, sum);
        chunk_dot<TY, 2, NT>(f, x, y, bp, i, sum);
        chunk_dot<TY, 3, NT>(f, x, y, bp, i, sum);
        const __m512 d = pair_ps(f0.d, f1.d);
        for (int t = 0; t < NT; ++t) {
            const float yd = y[t][i].d;
            // the mins' term, in each format's own ggml form
            if constexpr (TY == GGML_TYPE_Q2_K) {
                const __m512i b = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) y[t][i].bsums));
                const __m512i p = _mm512_madd_epi16(_mm512_inserti64x4(_mm512_castsi256_si512(f0.mins), f1.mins, 1), b);
                acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(-yd), pair_ps(f0.dmin, f1.dmin)), _mm512_cvtepi32_ps(p), acc[t]);
            } else if constexpr (has_mins8(TY)) {
                const __m256i b = _mm256_broadcastsi128_si256(_mm_load_si128(bs->p[t] + i));
                __m256i p = _mm256_madd_epi16(_mm256_inserti128_si256(_mm256_castsi128_si256(f0.mins), f1.mins, 1), b);
                if constexpr (TY == GGML_TYPE_Q4_K) {
                    const __m256 dm = _mm256_insertf128_ps(_mm256_set1_ps(f0.dmin), _mm_set1_ps(f1.dmin), 1);
                    accm[t] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(-yd), dm), _mm256_cvtepi32_ps(p), accm[t]);
                } else {
                    p = _mm256_add_epi32(p, _mm256_unpackhi_epi64(p, p));
                    p = _mm256_add_epi32(p, _mm256_shuffle_epi32(p, 1));
                    // ggml's own scalar form, so a compiler that fuses its multiply-add fuses this one too
                    const float m0 = -yd * f0.dmin, m1 = -yd * f1.dmin;
                    summs[0][t] += m0 * (float) _mm_cvtsi128_si32(_mm256_castsi256_si128(p));
                    summs[1][t] += m1 * (float) _mm_cvtsi128_si32(_mm256_extracti128_si256(p, 1));
                }
            }
            const __m512i s8 = _mm512_add_epi32(_mm512_shuffle_i64x2(sum[0][t], sum[1][t], _MM_SHUFFLE(1, 0, 1, 0)),
                                                _mm512_shuffle_i64x2(sum[0][t], sum[1][t], _MM_SHUFFLE(3, 2, 3, 2)));
            acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(yd), d), _mm512_cvtepi32_ps(s8), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        res[0][t] = hsum8(_mm512_castps512_ps256(acc[t]));
        res[1][t] = hsum8(_mm512_extractf32x8_ps(acc[t], 1));
        if constexpr (TY == GGML_TYPE_Q4_K) {
            __m256 a = _mm256_add_ps(accm[t], _mm256_permute_ps(accm[t], _MM_SHUFFLE(3, 2, 3, 2)));
            a = _mm256_add_ps(a, _mm256_movehdup_ps(a));
            res[0][t] += _mm256_cvtss_f32(a);
            res[1][t] += _mm_cvtss_f32(_mm256_extractf128_ps(a, 1));
        } else if constexpr (TY == GGML_TYPE_Q5_K) {
            res[0][t] += summs[0][t];
            res[1][t] += summs[1][t];
        }
    }
}

template <int TY, int NT>
void rows_nt(const uint8_t* w, size_t row_bytes, int nb, const block_q8_K* const* y, const Sums32* bs,
             const BiasPairs* bp, float* const* out, int r0, int r1) {
    float res[2][kMaxT];
    // a row pairs with the one half the range further on: two separate streams come from DRAM faster than one
    const int half = (r1 - r0 + 1) / 2;
    for (int r = r0; r < r0 + half; ++r) {
        const int q = r + half < r1 ? r + half : r;   // an odd range's last row pairs with itself
        pair_dot<TY, NT>(w + (size_t) r * row_bytes, w + (size_t) q * row_bytes, nb, y, bs, bp, res);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res[0][t];
            out[t][q] = res[1][t];
        }
    }
}

template <int TY>
void rows_ty(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const block_q8_K* y[kMaxT];
        for (int t = 0; t < k; ++t) y[t] = (const block_q8_K*) act[t0 + t];
        const Sums32 sums(y, has_mins8(TY) ? k : 0, nb);
        const BiasPairs bp(y, Fmt<TY>::bias != 0 ? k : 0, nb, Fmt<TY>::bias);
        float* const* o = out + t0;
        switch (k) {
            case 1: rows_nt<TY, 1>(w, row_bytes, nb, y, &sums, &bp, o, r0, r1); break;
            case 2: rows_nt<TY, 2>(w, row_bytes, nb, y, &sums, &bp, o, r0, r1); break;
            case 3: rows_nt<TY, 3>(w, row_bytes, nb, y, &sums, &bp, o, r0, r1); break;
            case 4: rows_nt<TY, 4>(w, row_bytes, nb, y, &sums, &bp, o, r0, r1); break;
            case 5: rows_nt<TY, 5>(w, row_bytes, nb, y, &sums, &bp, o, r0, r1); break;
            case 6: rows_nt<TY, 6>(w, row_bytes, nb, y, &sums, &bp, o, r0, r1); break;
            case 7: rows_nt<TY, 7>(w, row_bytes, nb, y, &sums, &bp, o, r0, r1); break;
            default: rows_nt<TY, kMaxT>(w, row_bytes, nb, y, &sums, &bp, o, r0, r1); break;
        }
    }
}

}  // namespace

bool kq512_supported(int type) noexcept {
    return type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_XS;
}

void kq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    switch (type) {
        case GGML_TYPE_Q2_K: rows_ty<GGML_TYPE_Q2_K>(w, row_bytes, n, act, nt, out, r0, r1); break;
        case GGML_TYPE_Q3_K: rows_ty<GGML_TYPE_Q3_K>(w, row_bytes, n, act, nt, out, r0, r1); break;
        case GGML_TYPE_Q4_K: rows_ty<GGML_TYPE_Q4_K>(w, row_bytes, n, act, nt, out, r0, r1); break;
        case GGML_TYPE_Q5_K: rows_ty<GGML_TYPE_Q5_K>(w, row_bytes, n, act, nt, out, r0, r1); break;
        case GGML_TYPE_Q6_K: rows_ty<GGML_TYPE_Q6_K>(w, row_bytes, n, act, nt, out, r0, r1); break;
        case GGML_TYPE_IQ4_XS: rows_ty<GGML_TYPE_IQ4_XS>(w, row_bytes, n, act, nt, out, r0, r1); break;
        default: break;
    }
}

}  // namespace basalt::kernels::cpu
