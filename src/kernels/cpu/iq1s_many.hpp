// src/kernels/cpu/iq1s_many.hpp - IQ1_S experts for many rows at once (a prompt's), on AVX-512 with VNNI; for files built with those flags.
//
// The decode kernels unpack a block of 256 weights again for every eight rows. Here a strip of an expert's rows is unpacked once and every token goes past it, in an order that keeps what is read again in the near caches:
// up to 96 matrix rows by at most 10 blocks are unpacked into the second cache, twelve tokens' inputs of those blocks stay in the first one.
//
// A weight is dw * ls * (g + s / 8): dw the block's scale, ls (1..15) and s (+-1) of its 32 weights, g (-1, 0, 1) from the grid. As bytes: a = 8 ls (g + 1) lies in 0..240, so vpdpbusd takes it with the token's signed bytes
// without a sign step, and 8 ls (g + s / 8) = a + ls (s - 8): the second part needs only the token's sums of 16 values. The integer sums are exact; a block's sum times dw d / 8 is added in fp32 as ggml does, in another order.
#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace basalt::kernels::cpu::many {

constexpr int kBlock = 256;                 // weights and values of a block
constexpr int kPack = 256 + 64;             // a packed block: 256 bytes, then sixteen int16 (a token: its sums of 16 values; a weight row: ls (s - 8)) and zeros
constexpr int kTokens = 12;                 // tokens a pass
constexpr int kStrip = 96;                  // matrix rows unpacked at a time
constexpr int kPanel = 10;                  // blocks of a row at a time
/// The formats: IQ1_S as above. IQ1_M: the shift s has a sign for every eight weights and ls one value for sixteen, so 8 w = ls (8 g + s) = 2 ls (4 (g + 1) + [s > 0]) - 9 ls: the bytes are ls times 0, 1, 4, 5, 8 or 9. IQ2_XXS: w = dw / 8 ls (+-8, 25 or 43): the bytes
/// are 43 +- g, their sums of 32 weights take ls (1..31) as a product of integers.
enum class Form { iq1s, iq1m, iq2xxs };
constexpr size_t block_bytes(Form f) { return f == Form::iq1s ? 50 : f == Form::iq1m ? 56 : 66; }   // a block of 256 weights in the pack

/// Bytes of a token's packed row of n values (a multiple of 256): its blocks, then a scale a block.
inline size_t row_bytes(int64_t n) { return (size_t) (n / kBlock) * kPack + (((size_t) (n / kBlock) * 4 + 63) & ~(size_t) 63); }
inline const float* row_scales(const uint8_t* p, int64_t n) { return (const float*) (p + (size_t) (n / kBlock) * kPack); }

/// A token's row as signed bytes, each block by its largest value (quantize_row_q8_K's rule).
inline void pack_row(const float* x, int64_t n, uint8_t* dst) {
    float* const d = (float*) (dst + (size_t) (n / kBlock) * kPack);
    for (int64_t b = 0; b < n / kBlock; ++b, x += kBlock, dst += kPack) {
        __m512 am = _mm512_setzero_ps(), hi = _mm512_set1_ps(-INFINITY);
        for (int j = 0; j < kBlock; j += 16) {
            const __m512 v = _mm512_loadu_ps(x + j);
            am = _mm512_max_ps(am, _mm512_abs_ps(v)), hi = _mm512_max_ps(hi, v);
        }
        const float a = _mm512_reduce_max_ps(am);
        std::memset(dst + kBlock, 0, kPack - kBlock);
        if (!(a > 0.f) || !std::isfinite(a)) {   // zeros; a value that is no number is the caller's to notice in the sums (d says so)
            std::memset(dst, 0, kBlock);
            d[b] = a == 0.f ? 0.f : NAN;
            continue;
        }
        const float mx = _mm512_reduce_max_ps(hi) == a ? a : -a, is = -127.f / mx;   // (ggml takes the sign of the first largest value: with both signs at the same size the other one only mirrors the block)
        const __m512 s = _mm512_set1_ps(is);
        const __m512i top = _mm512_set1_epi32(127);
        for (int j = 0; j < kBlock; j += 16) {
            const __m512i q = _mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(s, _mm512_loadu_ps(x + j))), top);
            _mm_storeu_si128((__m128i*) (dst + j), _mm512_cvtepi32_epi8(q));
            ((int16_t*) (dst + kBlock))[j / 16] = (int16_t) _mm512_reduce_add_epi32(q);
        }
        d[b] = 1.f / is;
    }
}

/// `nb` blocks of an IQ1_S row as packed blocks, their scales (dw / 8) into dw. `grid`: ggml's iq1s_grid.
inline void unpack_row(const uint8_t* w, int nb, const uint64_t* grid, uint8_t* a, float* dw) {
    const __m128i one = _mm_set1_epi16(1);
    for (int b = 0; b < nb; ++b, w += block_bytes(Form::iq1s), a += kPack) {
        uint16_t half;
        std::memcpy(&half, w, 2);
        dw[b] = 0.125f * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(half)));
        const __m128i qh = _mm_loadu_si128((const __m128i*) (w + 34));
        const __m128i ls = _mm_add_epi16(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 12), _mm_set1_epi16(7)), 1), one);
        const __m128i s8 = _mm_sub_epi16(_mm_or_si128(_mm_srai_epi16(qh, 15), one), _mm_set1_epi16(8));   // s - 8
        const __m128i co = _mm_mullo_epi16(ls, s8);
        _mm512_store_si512((void*) (a + kBlock), _mm512_castsi256_si512(_mm256_setzero_si256()));
        _mm512_store_si512((void*) (a + kBlock), _mm512_zextsi256_si512(_mm256_set_m128i(_mm_unpackhi_epi16(co, co), _mm_unpacklo_epi16(co, co))));   // 32 weights are two sums of 16
        const __m128i two = _mm_or_si128(_mm_slli_epi16(ls, 3), _mm_slli_epi16(ls, 12));   // bytes 8 ls (g = 0) and 16 ls (g = 1); g = -1 gives 0
        alignas(16) uint16_t lut[8], h[8];
        _mm_store_si128((__m128i*) lut, two), _mm_store_si128((__m128i*) h, qh);
        for (int j = 0; j < 4; ++j) {
            uint32_t q0, q1;
            std::memcpy(&q0, w + 2 + 8 * j, 4), std::memcpy(&q1, w + 6 + 8 * j, 4);
            const uint64_t i0 = _pdep_u64(q0, 0x00ff00ff00ff00ffULL) | _pdep_u64(h[2 * j], 0x0700070007000700ULL);
            const uint64_t i1 = _pdep_u64(q1, 0x00ff00ff00ff00ffULL) | _pdep_u64(h[2 * j + 1], 0x0700070007000700ULL);
            const __m256i lo = _mm256_set_epi64x((long long) grid[i0 >> 48], (long long) grid[(i0 >> 32) & 0xffff], (long long) grid[(i0 >> 16) & 0xffff], (long long) grid[i0 & 0xffff]);
            const __m256i hi = _mm256_set_epi64x((long long) grid[i1 >> 48], (long long) grid[(i1 >> 32) & 0xffff], (long long) grid[(i1 >> 16) & 0xffff], (long long) grid[i1 & 0xffff]);
            const __m512i g = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            const __m512i t = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16((short) lut[2 * j])), _mm256_set1_epi16((short) lut[2 * j + 1]), 1);
            _mm512_store_si512((void*) (a + 64 * j), _mm512_shuffle_epi8(t, g));
        }
    }
}

inline void unpack_iq1m(const uint8_t* w, int nb, const uint64_t* grid, uint8_t* a, float* dw) {
    static const auto times = [] {   // ls * i for ls = 1, 3 .. 15
        struct T { alignas(16) uint8_t v[8][16]; } t{};
        for (int l = 0; l < 8; ++l)
            for (int i = 0; i < 10; ++i) t.v[l][i] = (uint8_t) ((2 * l + 1) * i);
        return t;
    }();
    for (int b = 0; b < nb; ++b, w += 56, a += kPack) {
        uint16_t sc[4];
        std::memcpy(sc, w + 48, 8);
        const uint16_t half = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        dw[b] = 0.125f * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(half)));
        _mm512_store_si512((void*) (a + kBlock), _mm512_setzero_si512());
        int16_t* const co = (int16_t*) (a + kBlock);
        for (int j = 0; j < 4; ++j) {
            uint32_t q0, q1, qh;
            std::memcpy(&q0, w + 8 * j, 4), std::memcpy(&q1, w + 4 + 8 * j, 4), std::memcpy(&qh, w + 32 + 4 * j, 4);
            const uint64_t i0 = _pdep_u64(q0, 0x00ff00ff00ff00ffULL) | _pdep_u64(qh & 0x7777u, 0x0f000f000f000f00ULL);
            const uint64_t i1 = _pdep_u64(q1, 0x00ff00ff00ff00ffULL) | _pdep_u64((qh >> 16) & 0x7777u, 0x0f000f000f000f00ULL);
            const __m256i lo = _mm256_set_epi64x((long long) grid[i0 >> 48], (long long) grid[(i0 >> 32) & 0xffff], (long long) grid[(i0 >> 16) & 0xffff], (long long) grid[i0 & 0xffff]);
            const __m256i hi = _mm256_set_epi64x((long long) grid[i1 >> 48], (long long) grid[(i1 >> 32) & 0xffff], (long long) grid[(i1 >> 16) & 0xffff], (long long) grid[i1 & 0xffff]);
            const __m512i g1 = _mm512_add_epi8(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), _mm512_set1_epi8(1));
            const __mmask64 up = _cvtu64_mask64(~(_pdep_u64(_pext_u32(qh, 0x88888888u), 0x0101010101010101ULL) * 0xff));   // s > 0
            const __m512i four = _mm512_slli_epi16(g1, 2), at = _mm512_mask_add_epi8(four, up, four, _mm512_set1_epi8(1));
            const int l[4] = {sc[j] & 7, (sc[j] >> 3) & 7, (sc[j] >> 6) & 7, (sc[j] >> 9) & 7};
            __m512i t = _mm512_castsi128_si512(_mm_load_si128((const __m128i*) times.v[l[0]]));
            t = _mm512_inserti32x4(t, _mm_load_si128((const __m128i*) times.v[l[1]]), 1), t = _mm512_inserti32x4(t, _mm_load_si128((const __m128i*) times.v[l[2]]), 2), t = _mm512_inserti32x4(t, _mm_load_si128((const __m128i*) times.v[l[3]]), 3);
            _mm512_store_si512((void*) (a + 64 * j), _mm512_shuffle_epi8(t, at));
            for (int q = 0; q < 4; ++q) co[4 * j + q] = (int16_t) (-9 * (2 * l[q] + 1));
        }
    }
}

inline void unpack_iq2xxs(const uint8_t* w, int nb, const uint64_t* grid, uint8_t* a, float* dw) {
    const __m512i mid = _mm512_set1_epi8(43);
    for (int b = 0; b < nb; ++b, w += 66, a += kPack) {
        uint16_t half;
        std::memcpy(&half, w, 2);
        dw[b] = 0.125f * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(half)));
        int16_t* const co = (int16_t*) (a + kBlock);
        uint8_t* const ls = a + kBlock + 32;   // where a token's blocks hold zeros: the products of the sums do not see it
        for (int j = 0; j < 4; ++j) {
            uint32_t q[4];
            std::memcpy(q, w + 2 + 16 * j, 16);
            const __m512i g = _mm512_set_epi64((long long) grid[q[2] >> 24], (long long) grid[(q[2] >> 16) & 255], (long long) grid[(q[2] >> 8) & 255], (long long) grid[q[2] & 255], (long long) grid[q[0] >> 24], (long long) grid[(q[0] >> 16) & 255],
                                               (long long) grid[(q[0] >> 8) & 255], (long long) grid[q[0] & 255]);
            // seven bits of signs for eight weights, the eighth makes their number even
            const uint64_t s7 = _pdep_u64((uint64_t) (q[1] & 0x0fffffffu) | ((uint64_t) (q[3] & 0x0fffffffu) << 28), 0x7f7f7f7f7f7f7f7fULL);
            uint64_t p = s7 ^ (s7 >> 4);
            p ^= p >> 2, p ^= p >> 1;
            const __mmask64 neg = _cvtu64_mask64(s7 | ((p & 0x0101010101010101ULL) << 7));
            _mm512_store_si512((void*) (a + 64 * j), _mm512_mask_sub_epi8(_mm512_add_epi8(mid, g), neg, mid, g));
            const int sa = 2 * (int) (q[1] >> 28) + 1, sb = 2 * (int) (q[3] >> 28) + 1;
            ls[2 * j] = (uint8_t) sa, ls[2 * j + 1] = (uint8_t) sb;
            co[4 * j] = co[4 * j + 1] = (int16_t) (-43 * sa), co[4 * j + 2] = co[4 * j + 3] = (int16_t) (-43 * sb);
        }
        std::memset(ls + 8, 0, 24);
    }
}

/// res[t] += a row's nb blocks times NT tokens': `y` holds the tokens' blocks as pack_group lays them, `d` their scales, sixteen floats a block.
template <Form FO, int NT>
inline void dot(const uint8_t* __restrict a, const float* __restrict dw, int nb, const uint8_t* __restrict y, const float* __restrict d, float* __restrict res) {
    __m512 f[NT];
    for (int t = 0; t < NT; ++t) f[t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b, a += kPack, y += (size_t) NT * kPack, d += 16) {
        __m512i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            const __m512i w = _mm512_load_si512((const void*) (a + 64 * j));
            if constexpr (FO == Form::iq2xxs) {
                const __m512i ls = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(a[kBlock + 32 + 2 * j])), _mm256_set1_epi32(a[kBlock + 33 + 2 * j]), 1);
                for (int t = 0; t < NT; ++t)
                    s[t] = _mm512_add_epi32(s[t], _mm512_mullo_epi32(ls, _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, _mm512_load_si512((const void*) (y + 64 * (size_t) (j * NT + t))))));
            } else {
                for (int t = 0; t < NT; ++t) s[t] = _mm512_dpbusd_epi32(s[t], w, _mm512_load_si512((const void*) (y + 64 * (size_t) (j * NT + t))));
            }
        }
        const __m512i c = _mm512_load_si512((const void*) (a + kBlock));
        alignas(64) float sc[16];
        _mm512_store_ps(sc, _mm512_mul_ps(_mm512_set1_ps(dw[b]), _mm512_load_ps(d)));
        for (int t = 0; t < NT; ++t) {
            if constexpr (FO == Form::iq1m) s[t] = _mm512_add_epi32(s[t], s[t]);
            s[t] = _mm512_dpwssd_epi32(s[t], c, _mm512_load_si512((const void*) (y + 64 * (size_t) (4 * NT + t))));
            f[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s[t]), _mm512_set1_ps(sc[t]), f[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] += _mm512_reduce_add_ps(f[t]);
}

template <Form FO>
inline void dots(int nt, const uint8_t* a, const float* dw, int nb, const uint8_t* y, const float* d, float* res) {
    switch (nt) {
        case 1: dot<FO, 1>(a, dw, nb, y, d, res); break;
        case 2: dot<FO, 2>(a, dw, nb, y, d, res); break;
        case 3: dot<FO, 3>(a, dw, nb, y, d, res); break;
        case 4: dot<FO, 4>(a, dw, nb, y, d, res); break;
        case 5: dot<FO, 5>(a, dw, nb, y, d, res); break;
        case 6: dot<FO, 6>(a, dw, nb, y, d, res); break;
        case 7: dot<FO, 7>(a, dw, nb, y, d, res); break;
        case 8: dot<FO, 8>(a, dw, nb, y, d, res); break;
        case 9: dot<FO, 9>(a, dw, nb, y, d, res); break;
        case 10: dot<FO, 10>(a, dw, nb, y, d, res); break;
        case 11: dot<FO, 11>(a, dw, nb, y, d, res); break;
        default: dot<FO, 12>(a, dw, nb, y, d, res); break;
    }
}

/// A thread's own room.
struct Scratch {
    alignas(64) uint8_t a[2 * kStrip * kPanel * kPack];    // the strip's rows, unpacked: gate and up, or down
    alignas(64) uint8_t y[kTokens * kPanel * kPack];       // a pass's tokens, a panel of blocks
    alignas(64) float d[16 * kPanel];
    float dw[2 * kStrip * kPanel];
};

/// nt <= kTokens tokens' blocks [p, p + pb) one behind the other in the order dot() reads them: for each block the tokens' first 64 bytes, their second, ..., their sums.
inline void pack_group(const uint8_t* const* rows, int64_t n, int nt, int p, int pb, Scratch& k) {
    for (int b = 0; b < pb; ++b) {
        uint8_t* const to = k.y + (size_t) b * (size_t) nt * kPack;
        for (int t = 0; t < nt; ++t) {
            const uint8_t* const from = rows[t] + (size_t) (p + b) * kPack;
            for (int j = 0; j < 5; ++j) _mm512_store_si512((void*) (to + 64 * (size_t) (j * nt + t)), _mm512_load_si512((const void*) (from + 64 * j)));
            k.d[16 * b + t] = row_scales(rows[t], n)[p + b];
        }
        for (int t = nt; t < 16; ++t) k.d[16 * b + t] = 0.f;
    }
}

/// Bytes that this thread will need next, asked for a few lines at a time while it computes: an expert's bytes take 0.2 ms out of RAM, in which the cores would stand.
struct Ahead {
    const uint8_t* p[2] = {nullptr, nullptr};
    size_t left[2] = {0, 0};
    int each = 0;   // lines a call
    void pull() {
        for (int i = 0; i < each; ++i) {
            const int m = left[0] > 0 ? 0 : 1;
            if (left[m] == 0) return;
            _mm_prefetch((const char*) p[m], _MM_HINT_T1);
            p[m] += 64, left[m] -= std::min<size_t>(64, left[m]);
        }
    }
};

/// sums[m][r - r0][t] for matrix m < nm (w + m * w_off), rows [r0, r1), r1 - r0 <= kStrip, of n weights, and nt tokens (`y`: their packed rows); a row of sums has `stride` floats, a matrix kStrip rows.
template <Form FO>
inline void strip_of(const uint8_t* w, size_t w_off, int nm, size_t w_row, int64_t n, const uint64_t* grid, const uint8_t* const* y, int nt, int r0, int r1, float* sums, size_t stride, Scratch& k, Ahead next) {
    const int nb = (int) (n / kBlock), rows = r1 - r0;
    if (const size_t lines = (next.left[0] + next.left[1] + 63) / 64; lines > 0) {
        const size_t calls = (size_t) nm * (size_t) rows * (size_t) ((nb + kPanel - 1) / kPanel) * (size_t) ((nt + kTokens - 1) / kTokens);
        next.each = (int) ((lines + calls - 1) / calls);
    }
    for (int m = 0; m < nm; ++m)
        for (int r = 0; r < rows; ++r) std::memset(sums + (size_t) (m * kStrip + r) * stride, 0, (size_t) nt * 4);
    for (int p = 0; p < nb; p += kPanel) {
        const int pb = std::min(kPanel, nb - p);
        for (int m = 0; m < nm; ++m)
            for (int r = 0; r < rows; ++r) {
                const uint8_t* const from = w + (size_t) m * w_off + (size_t) (r0 + r) * w_row + (size_t) p * block_bytes(FO);
                uint8_t* const to = k.a + (size_t) (m * rows + r) * (size_t) pb * kPack;
                float* const dw = k.dw + (size_t) (m * rows + r) * (size_t) pb;
                if constexpr (FO == Form::iq1s) unpack_row(from, pb, grid, to, dw);
                else if constexpr (FO == Form::iq1m) unpack_iq1m(from, pb, grid, to, dw);
                else unpack_iq2xxs(from, pb, grid, to, dw);
            }
        for (int t = 0; t < nt; t += kTokens) {
            const int g = std::min(kTokens, nt - t);
            pack_group(y + t, n, g, p, pb, k);
            for (int m = 0; m < nm; ++m)
                for (int r = 0; r < rows; ++r) {
                    dots<FO>(g, k.a + (size_t) (m * rows + r) * (size_t) pb * kPack, k.dw + (size_t) (m * rows + r) * (size_t) pb, pb, k.y, k.d, sums + (size_t) (m * kStrip + r) * stride + t);
                    next.pull();
                }
        }
    }
}

/// strip_of for a format that is known at run time; `grid`: the format's (iq1s_grid for both IQ1, iq2xxs_grid).
inline void strip(Form f, const uint8_t* w, size_t w_off, int nm, size_t w_row, int64_t n, const uint64_t* grid, const uint8_t* const* y, int nt, int r0, int r1, float* sums, size_t stride, Scratch& k, Ahead next = {}) {
    if (f == Form::iq1s) strip_of<Form::iq1s>(w, w_off, nm, w_row, n, grid, y, nt, r0, r1, sums, stride, k, next);
    else if (f == Form::iq1m) strip_of<Form::iq1m>(w, w_off, nm, w_row, n, grid, y, nt, r0, r1, sums, stride, k, next);
    else strip_of<Form::iq2xxs>(w, w_off, nm, w_row, n, grid, y, nt, r0, r1, sums, stride, k, next);
}

/// exp for the gate: |error| below 2 in the last place over what fp32 holds (the polynomial of degree 6 on +-ln2 / 2)
inline __m512 exp_ps(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.7f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x));
    __m512 p = _mm512_set1_ps(1.3888889e-3f);
    for (float c : {8.3333333e-3f, 4.1666667e-2f, 1.6666667e-1f, 0.5f, 1.f, 1.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    return _mm512_scalef_ps(p, n);
}

/// h = silu(g) u for a strip's sums, into the tokens' rows h[t][r0..r1). limit > 0: g at most that, u within +-that.
inline void glu(const float* g, const float* u, size_t stride, int nt, int r0, int r1, float limit, float* const* h) {
    alignas(64) float gt[kStrip], ut[kStrip];
    const __m512 one = _mm512_set1_ps(1.f), top = _mm512_set1_ps(limit), low = _mm512_set1_ps(-limit);
    const int m = r1 - r0;
    for (int t = 0; t < nt; ++t) {
        for (int r = 0; r < m; ++r) gt[r] = g[(size_t) r * stride + t], ut[r] = u[(size_t) r * stride + t];
        for (int r = 0; r < m; r += 16) {
            const __mmask16 k = m - r >= 16 ? (__mmask16) 0xffff : (__mmask16) ((1u << (m - r)) - 1);
            __m512 a = _mm512_maskz_load_ps(k, gt + r), b = _mm512_maskz_load_ps(k, ut + r);
            if (limit > 0.f) a = _mm512_min_ps(a, top), b = _mm512_max_ps(_mm512_min_ps(b, top), low);
            const __m512 s = _mm512_div_ps(a, _mm512_add_ps(one, exp_ps(_mm512_sub_ps(_mm512_setzero_ps(), a))));
            _mm512_mask_storeu_ps(h[t] + r0 + r, k, _mm512_mul_ps(s, b));
        }
    }
}

}  // namespace basalt::kernels::cpu::many
