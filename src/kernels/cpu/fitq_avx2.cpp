// src/kernels/cpu/fitq_avx2.cpp - FITQ 2.0 AVX2 kernels (no VNNI required).
// Vectorizes ring state extraction via 16-byte vpshufb across all 15 codes (fq0p5..fq6) and plain8,
// with full-width V=8/V=16 decoding and zero-spill streaming reductions.
// Bit-identical to fitq_cpu.cpp scalar reference on every code.
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/platform/compiler.hpp"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace basalt::kernels::cpu::fitq_detail {
namespace {

BASALT_FORCEINLINE float hmax_f32_avx2(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

BASALT_FORCEINLINE int32_t hsum_i32_avx2(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

BASALT_FORCEINLINE void apply_signs_8(__m256& v, uint32_t mask8) noexcept {
    const __m256i bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i m = _mm256_and_si256(_mm256_set1_epi32((int) mask8), bit);
    const __m256i sgn = _mm256_slli_epi32(_mm256_cmpeq_epi32(m, bit), 31);
    v = _mm256_xor_ps(v, _mm256_castsi256_ps(sgn));
}

// Exact same butterfly order and final scale as fitq_cpu.cpp hadamard128_f32.
BASALT_FORCEINLINE void fwht128_avx2(__m256 r[16]) noexcept {
    const __m256i neg_odd = _mm256_setr_epi32(0, 0x80000000u, 0, 0x80000000u, 0, 0x80000000u, 0, 0x80000000u);
    const __m256i neg_hi2 = _mm256_setr_epi32(0, 0, 0x80000000u, 0x80000000u, 0, 0, 0x80000000u, 0x80000000u);
    const __m256i neg_hi4 = _mm256_setr_epi32(0, 0, 0, 0, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u);
    for (int i = 0; i < 16; ++i) {
        __m256 v = r[i];
        v = _mm256_add_ps(_mm256_xor_ps(v, _mm256_castsi256_ps(neg_odd)), _mm256_permute_ps(v, _MM_SHUFFLE(2, 3, 0, 1)));
        v = _mm256_add_ps(_mm256_xor_ps(v, _mm256_castsi256_ps(neg_hi2)), _mm256_permute_ps(v, _MM_SHUFFLE(1, 0, 3, 2)));
        r[i] = _mm256_add_ps(_mm256_xor_ps(v, _mm256_castsi256_ps(neg_hi4)), _mm256_permute2f128_ps(v, v, 0x01));
    }
    for (int len = 1; len < 16; len <<= 1)
        for (int i = 0; i < 16; i += len << 1)
            for (int j = i; j < i + len; ++j) {
                const __m256 a = r[j], c = r[j + len];
                r[j] = _mm256_add_ps(a, c);
                r[j + len] = _mm256_sub_ps(a, c);
            }
    const __m256 scale = _mm256_set1_ps(1.0f / std::sqrt((float) kFitqHad));
    for (int i = 0; i < 16; ++i) r[i] = _mm256_mul_ps(r[i], scale);
}

// Unified 16-byte vpshufb state-extraction table for all 15 codes (fq0p5..fq6).
// Every 8 consecutive steps fit in a single 16-byte (4-word) window:
//   - wrap == true  (g == 0 && wc > 4): window is {w[wc-1], w[0], w[1], w[2]} via alignr.
//   - wrap == false (all other groups): window is {w[base], w[base+1], w[base+2], w[base+3]}.
enum ExtractKind : int {
    kExtByte32 = 0,   // L=32, all 8 steps byte-aligned (single vpshufb)
    kExtShift32 = 1,  // L=32, arbitrary bit shifts (2x vpshufb + sllv + srlv + or)
    kExtShift24 = 2,  // L=24, arbitrary bit shifts (1x vpshufb + sllv + srli 8)
};

struct Shuf4Group {
    int base;
    bool wrap;
    alignas(32) int8_t shuf_hi[32];
    alignas(32) int8_t shuf_lo[32];
    alignas(32) int32_t shl[8];
    alignas(32) int32_t shr[8];
};

struct Shuf4Tab {
    int wc;
    int n_groups;
    Shuf4Group g[8];
};

Shuf4Tab build_shuf4_tab(int idx) {
    const FitqCodeDesc& c = kFitqCodes[idx];
    const int n_steps = 256 / c.V;
    const int wc = (n_steps * c.kS_c + 31) / 32;
    const int B = n_steps * c.kS_c;
    const int n_bytes = wc * 4;
    const int n_groups = n_steps / 8;  // 8 for V=4, 4 for V=8, 2 for V=16
    Shuf4Tab t{};
    t.wc = wc;
    t.n_groups = n_groups;
    for (int g = 0; g < n_groups; ++g) {
        Shuf4Group& sg = t.g[g];
        const bool wrap = (g == 0 && wc > 4);
        sg.wrap = wrap;
        int min_wi = wc;
        if (!wrap && wc > 4) {
            for (int j = 0; j < 8; ++j) {
                const int step = g * 8 + j;
                int s0 = (step + 1) * c.kS_c - c.L;
                if (s0 < 0) s0 += B;
                const int wi = s0 >> 5;
                if (wi < min_wi) min_wi = wi;
            }
            sg.base = std::max(0, std::min(min_wi, wc - 4));
        } else {
            sg.base = 0;
        }
        auto le_idx = [&](int b_msb) -> int8_t {
            if (b_msb >= n_bytes) b_msb -= n_bytes;
            const int wi = b_msb >> 2;
            const int wb = b_msb & 3;
            const int ww = wrap ? ((wi == wc - 1) ? 0 : (wi + 1)) : (wi - sg.base);
            return (int8_t) (ww * 4 + (3 - wb));
        };
        std::memset(sg.shuf_hi, -1, sizeof(sg.shuf_hi));
        std::memset(sg.shuf_lo, -1, sizeof(sg.shuf_lo));
        for (int j = 0; j < 8; ++j) {
            const int step = g * 8 + j;
            int s0 = (step + 1) * c.kS_c - c.L;
            if (s0 < 0) s0 += B;
            const int byte0 = s0 >> 3;
            const int bit_off = s0 & 7;
            if (c.L == 32) {
                sg.shuf_hi[4 * j + 3] = le_idx(byte0);
                sg.shuf_hi[4 * j + 2] = le_idx(byte0 + 1);
                sg.shuf_hi[4 * j + 1] = le_idx(byte0 + 2);
                sg.shuf_hi[4 * j + 0] = le_idx(byte0 + 3);
                if (bit_off == 0) {
                    sg.shl[j] = 0;
                    sg.shr[j] = 8;
                } else {
                    sg.shuf_lo[4 * j + 0] = le_idx(byte0 + 4);
                    sg.shl[j] = bit_off;
                    sg.shr[j] = 8 - bit_off;
                }
            } else {  // L == 24
                sg.shuf_hi[4 * j + 3] = le_idx(byte0);
                sg.shuf_hi[4 * j + 2] = le_idx(byte0 + 1);
                sg.shuf_hi[4 * j + 1] = le_idx(byte0 + 2);
                sg.shuf_hi[4 * j + 0] = (bit_off == 0) ? (int8_t) -1 : le_idx(byte0 + 3);
                sg.shl[j] = bit_off;
                sg.shr[j] = 0;
            }
        }
    }
    return t;
}

const Shuf4Tab& shuf4_tab(int idx) {
    static const Shuf4Tab tabs[kFitqCodeCount] = {
        build_shuf4_tab(0),  build_shuf4_tab(1),  build_shuf4_tab(2),  build_shuf4_tab(3),  build_shuf4_tab(4),
        build_shuf4_tab(5),  build_shuf4_tab(6),  build_shuf4_tab(7),  build_shuf4_tab(8),  build_shuf4_tab(9),
        build_shuf4_tab(10), build_shuf4_tab(11), build_shuf4_tab(12), build_shuf4_tab(13), build_shuf4_tab(14),
    };
    const unsigned u = (unsigned) idx;
    return tabs[u < (unsigned) kFitqCodeCount ? u : 0u];
}

// Compile-time shuffle masks for V=4 byte-aligned codes (kS_c=8, L=32, wc=16: fq2, fq3, fq4, fq5, fq6).
// Zero table loads and single shared mask across g=0..6.
enum Byte8Pos : int { kB8First = 0, kB8Mid = 1, kB8Last = 2 };

template<int Pos>
BASALT_FORCEINLINE __m256i extract_byte8(const uint32_t* w, int g) noexcept {
    __m128i w4;
    __m256i shuf;
    if constexpr (Pos == kB8First) {
        w4 = _mm_set_epi32(0, (int) w[1], (int) w[0], (int) w[15]);
        shuf = _mm256_setr_epi8(
            7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
            11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11);
    } else if constexpr (Pos == kB8Mid) {
        w4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 2 * g - 1));
        shuf = _mm256_setr_epi8(
            7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
            11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11);
    } else {
        w4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 12));
        shuf = _mm256_setr_epi8(
            11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11,
            15, 8, 9, 10, 14, 15, 8, 9, 13, 14, 15, 8, 12, 13, 14, 15);
    }
    return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(w4), shuf);
}

template<bool Wrap>
BASALT_FORCEINLINE __m256i load_w4(const uint32_t* w, int wc, int base) noexcept {
    __m128i w4;
    if constexpr (Wrap) {
        const __m128i head = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w));
        const __m128i last = _mm_set1_epi32((int) w[wc - 1]);
        w4 = _mm_alignr_epi8(head, last, 12);  // {w[wc-1], w[0], w[1], w[2]}
    } else {
        w4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + base));
    }
    return _mm256_broadcastsi128_si256(w4);
}

template<int Kind, bool Wrap>
BASALT_FORCEINLINE __m256i extract_st(const uint32_t* w, int wc, int base, __m256i sh_hi, __m256i sh_lo,
                                      __m256i shl, __m256i shr) noexcept {
    const __m256i wv = load_w4<Wrap>(w, wc, base);
    const __m256i hi = _mm256_shuffle_epi8(wv, sh_hi);
    if constexpr (Kind == kExtByte32) {
        return hi;
    } else if constexpr (Kind == kExtShift24) {
        return _mm256_srli_epi32(_mm256_sllv_epi32(hi, shl), 8);
    } else {
        const __m256i lo = _mm256_shuffle_epi8(wv, sh_lo);
        return _mm256_or_si256(_mm256_sllv_epi32(hi, shl), _mm256_srlv_epi32(lo, shr));
    }
}

BASALT_FORCEINLINE __m256i q2_bytes(__m256i x, __m256i k0F) noexcept {
    return _mm256_add_epi8(_mm256_and_si256(x, k0F), _mm256_and_si256(_mm256_srli_epi32(x, 4), k0F));
}

template<int Mode, int FBits>
BASALT_FORCEINLINE __m256i pack_v4_state(const uint32_t* w, int wc, int g, __m256i st, __m256i k0, __m256i k1) noexcept {
    const __m256i k0F = _mm256_set1_epi32(0x0F0F0F0Fu);
    const __m256i A = _mm256_mullo_epi32(st, k0);
    __m256i cw;
    if constexpr (Mode == kFitqModeQ2) {
        cw = q2_bytes(A, k0F);
    } else if constexpr (Mode == kFitqModeQ3) {
        const __m256i Bw = _mm256_mullo_epi32(st, k1);
        cw = _mm256_add_epi8(q2_bytes(A, k0F), _mm256_and_si256(Bw, k0F));
    } else {
        const __m256i Bw = _mm256_mullo_epi32(st, k1);
        cw = _mm256_add_epi8(q2_bytes(A, k0F), q2_bytes(Bw, k0F));
    }
    if constexpr (FBits == 0) {
        return cw;
    } else if constexpr (FBits == 1) {
        const __m256i u = _mm256_set1_epi32((int) w[wc + g]);
        const __m256i fw = _mm256_and_si256(_mm256_srlv_epi32(u, _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)),
                                            _mm256_set1_epi32(0x01010101u));
        return _mm256_add_epi8(cw, _mm256_slli_epi32(fw, 3));
    } else if constexpr (FBits == 2) {
        const __m128i p0 = _mm_set1_epi32((int) w[wc + 2 * g]);
        const __m128i p1 = _mm_set1_epi32((int) w[wc + 2 * g + 1]);
        const __m256i u = _mm256_set_m128i(p1, p0);
        const __m256i fw = _mm256_and_si256(_mm256_srlv_epi32(u, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6)),
                                            _mm256_set1_epi32(0x03030303u));
        return _mm256_add_epi8(cw, _mm256_slli_epi32(fw, 2));
    } else if constexpr (FBits == 3) {
        const uint32_t* pw = w + wc + 3 * g;
        const int u0 = (int) pw[0], u1 = (int) pw[1], u2 = (int) pw[2];
        const __m256i v = _mm256_setr_epi32(u0, u0, u1, u1, u2, u2, u0, u1);
        const __m256i z = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, u1, u2);
        const __m256i fw_a = _mm256_and_si256(_mm256_srlv_epi32(v, _mm256_setr_epi32(0, 3, 0, 3, 0, 3, 6, 7)),
                                              _mm256_setr_epi32(0x07070707, 0x07070707, 0x07070707, 0x07070707,
                                                                0x07070707, 0x07070707, 0x03030303, 0x01010101));
        const __m256i fw_b = _mm256_and_si256(_mm256_srlv_epi32(z, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 4, 5)),
                                              _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0x04040404, 0x06060606));
        const __m256i fw = _mm256_or_si256(fw_a, fw_b);
        const __m256i cw2 = _mm256_add_epi8(cw, cw), cw4 = _mm256_add_epi8(cw2, cw2);
        const __m256i fw2 = _mm256_add_epi8(fw, fw), fw4 = _mm256_add_epi8(fw2, fw2), fw8 = _mm256_add_epi8(fw4, fw4);
        return _mm256_xor_si256(_mm256_add_epi8(cw4, _mm256_sub_epi8(fw8, fw)), _mm256_set1_epi8((char) 0x80u));
    } else {
        const __m128i u4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + wc + 4 * g));
        const __m128i flo = _mm_and_si128(u4, _mm_set1_epi32(0x0F0F0F0Fu));
        const __m128i fhi = _mm_and_si128(_mm_srli_epi32(u4, 4), _mm_set1_epi32(0x0F0F0F0Fu));
        const __m256i fw = _mm256_set_m128i(_mm_unpackhi_epi32(flo, fhi), _mm_unpacklo_epi32(flo, fhi));
        const __m256i cw3 = _mm256_add_epi8(cw, _mm256_add_epi8(cw, cw));
        return _mm256_xor_si256(_mm256_add_epi8(cw3, _mm256_slli_epi32(fw, 2)), _mm256_set1_epi8((char) 0x80u));
    }
}

BASALT_FORCEINLINE void prefetch_next(const uint32_t* wb, const uint32_t* bp, int b, int n_blocks, int band,
                                      int band_end, size_t band_w, size_t blk_w) noexcept {
    const uint32_t* pf = (b + 1 < n_blocks) ? (bp + blk_w) : (band + 1 < band_end ? wb + band_w : nullptr);
    if (pf) {
        const char* p = reinterpret_cast<const char*>(pf);
        const size_t bytes = blk_w * 4u;
        for (size_t off = 0; off < bytes; off += 64) _mm_prefetch(p + off, _MM_HINT_T0);
    }
}

BASALT_FORCEINLINE __m256i pair_sum_i32(__m256i a, __m256i b) noexcept {
    return _mm256_add_epi32(_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
}

BASALT_FORCEINLINE __m256i quad_sum_i32(__m256i a, __m256i b) noexcept {
    return _mm256_add_epi32(_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
}

template<int Mode, int FBits, int Kind, int Pos>
BASALT_FORCEINLINE __m256i v4_decode_one(const uint32_t* p, int wc, int g, const Shuf4Group& sg,
                                         __m256i k0, __m256i k1) noexcept {
    __m256i st;
    if constexpr (Kind == kExtByte32) {
        st = extract_byte8<Pos>(p, g);
    } else {
        const __m256i sh_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(sg.shuf_hi));
        const __m256i sh_lo = (Kind == kExtShift32)
            ? _mm256_load_si256(reinterpret_cast<const __m256i*>(sg.shuf_lo))
            : _mm256_setzero_si256();
        const __m256i shl = _mm256_load_si256(reinterpret_cast<const __m256i*>(sg.shl));
        const __m256i shr = (Kind == kExtShift32)
            ? _mm256_load_si256(reinterpret_cast<const __m256i*>(sg.shr))
            : _mm256_setzero_si256();
        st = extract_st<Kind, Pos == kB8First>(p, wc, sg.base, sh_hi, sh_lo, shl, shr);
    }
    return pack_v4_state<Mode, FBits>(p, (Kind == kExtByte32) ? 16 : wc, g, st, k0, k1);
}

// One group g (8 steps = 2 rows per lane half) of V=4 across all 8 tiles in a 128-wide block.
// Wrap and Byte8Pos are hoisted out of the tk=0..7 loop so there are zero branches in the inner loop.
template<int NT, int Mode, int FBits, int Kind, bool XorS8, int TileGroup, int Pos>
BASALT_FORCEINLINE void v4_group_tiles(const uint32_t* bp, int W, int wc, int g, const Shuf4Group& sg,
                                       __m256i k0, __m256i k1, __m256i kOnes,
                                       const int8_t* const (&ap)[NT], __m256i (&sum)[NT]) noexcept {
    const uint32_t* tp = bp;
    if constexpr (!XorS8 && TileGroup == 4) {
        // Unsigned max weight <= 30 (fq1p75): 4 * (2 * 30 * 127) = 30,480 < 32,767.
        for (int tk = 0; tk < 8; tk += 4) {
            __m256i p[NT];
            for (int t = 0; t < NT; ++t) p[t] = _mm256_setzero_si256();
            for (int s = 0; s < 4; ++s, tp += W) {
                const __m256i qv = v4_decode_one<Mode, FBits, Kind, Pos>(tp, wc, g, sg, k0, k1);
                for (int t = 0; t < NT; ++t) {
                    const __m256i av = _mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(ap[t] + (tk + s) * 16)));
                    p[t] = _mm256_add_epi16(p[t], _mm256_maddubs_epi16(qv, av));
                }
            }
            for (int t = 0; t < NT; ++t) sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(p[t], kOnes));
        }
    } else if constexpr (!XorS8 && NT >= 4) {
        // At NT>=4 keep zero p[NT] live across decode so the inner loop stays register-resident on AVX2.
        for (int tk = 0; tk < 8; ++tk, tp += W) {
            const __m256i qv = v4_decode_one<Mode, FBits, Kind, Pos>(tp, wc, g, sg, k0, k1);
            for (int t = 0; t < NT; ++t) {
                const __m256i av = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(ap[t] + tk * 16)));
                sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(_mm256_maddubs_epi16(qv, av), kOnes));
            }
        }
    } else if constexpr (!XorS8) {
        // Unsigned max weight <= 57 (fq2..fq4p5): 2 * (2 * 57 * 127) = 28,956 < 32,767.
        for (int tk = 0; tk < 8; tk += 2, tp += 2 * W) {
            const __m256i qv0 = v4_decode_one<Mode, FBits, Kind, Pos>(tp, wc, g, sg, k0, k1);
            if constexpr (NT == 1) {
                const __m256i qv1 = v4_decode_one<Mode, FBits, Kind, Pos>(tp + W, wc, g, sg, k0, k1);
                const __m256i av0 = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(ap[0] + tk * 16)));
                const __m256i av1 = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(ap[0] + (tk + 1) * 16)));
                const __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(qv0, av0),
                                                   _mm256_maddubs_epi16(qv1, av1));
                sum[0] = _mm256_add_epi32(sum[0], _mm256_madd_epi16(p, kOnes));
            } else {
                __m256i p[NT];
                for (int t = 0; t < NT; ++t) {
                    const __m256i av0 = _mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(ap[t] + tk * 16)));
                    p[t] = _mm256_maddubs_epi16(qv0, av0);
                }
                const __m256i qv1 = v4_decode_one<Mode, FBits, Kind, Pos>(tp + W, wc, g, sg, k0, k1);
                for (int t = 0; t < NT; ++t) {
                    const __m256i av1 = _mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(ap[t] + (tk + 1) * 16)));
                    p[t] = _mm256_add_epi16(p[t], _mm256_maddubs_epi16(qv1, av1));
                    sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(p[t], kOnes));
                }
            }
        }
    } else {
        for (int tk = 0; tk < 8; ++tk, tp += W) {
            const __m256i qv = v4_decode_one<Mode, FBits, Kind, Pos>(tp, wc, g, sg, k0, k1);
            const __m256i qa = _mm256_abs_epi8(qv);
            for (int t = 0; t < NT; ++t) {
                const __m256i av = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(ap[t] + tk * 16)));
                const __m256i sa = _mm256_sign_epi8(av, qv);
                sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(_mm256_maddubs_epi16(qa, sa), kOnes));
            }
        }
    }
}

template<int NT, int Mode, int FBits, int Kind, bool XorS8, int TileGroup>
BASALT_FORCEINLINE void v4_run_group(const uint32_t* bp, int W, const Shuf4Tab& tab, int g,
                                     __m256i k0, __m256i k1, __m256i kOnes,
                                     const int8_t* const (&ap)[NT], __m256i (&sum)[NT]) noexcept {
    for (int t = 0; t < NT; ++t) sum[t] = _mm256_setzero_si256();
    if (g == 0) {
        v4_group_tiles<NT, Mode, FBits, Kind, XorS8, TileGroup, kB8First>(
            bp, W, tab.wc, g, tab.g[g], k0, k1, kOnes, ap, sum);
    } else if (g < 7) {
        v4_group_tiles<NT, Mode, FBits, Kind, XorS8, TileGroup, kB8Mid>(
            bp, W, tab.wc, g, tab.g[g], k0, k1, kOnes, ap, sum);
    } else {
        v4_group_tiles<NT, Mode, FBits, Kind, XorS8, TileGroup, kB8Last>(
            bp, W, tab.wc, g, tab.g[g], k0, k1, kOnes, ap, sum);
    }
}

template<int NT, int Mode, int FBits, int Kind, bool XorS8, int TileGroup>
void run_v4_nt(int W, const uint32_t* w, const float* s_row, float unit, float c_eff, int n_in,
               const FitqAct* const* a, float* const* out, int r0, int r1, const Shuf4Tab& tab) {
    const int n_blocks = n_in / kFitqHad;
    const int kt_n = n_in / 16;
    const size_t band_w = (size_t) kt_n * (size_t) W;
    const size_t blk_w = (size_t) 8 * (size_t) W;
    const __m256i kOnes = _mm256_set1_epi16(1);
    const __m256 kUnit = _mm256_set1_ps(unit);
    const __m256 kNegC = _mm256_set1_ps(-c_eff);
    const __m256i k0 = _mm256_setr_epi32((int) kFitqK0[0], (int) kFitqK0[1], (int) kFitqK0[2], (int) kFitqK0[3],
                                         (int) kFitqK0[0], (int) kFitqK0[1], (int) kFitqK0[2], (int) kFitqK0[3]);
    const __m256i k1 = _mm256_setr_epi32((int) kFitqK1[0], (int) kFitqK1[1], (int) kFitqK1[2], (int) kFitqK1[3],
                                         (int) kFitqK1[0], (int) kFitqK1[1], (int) kFitqK1[2], (int) kFitqK1[3]);
    const int band_end = r1 / 16;
    for (int band = r0 / 16; band < band_end; ++band) {
        const uint32_t* wb = w + (size_t) band * band_w;
        alignas(32) float facc_mem[NT][2][8];
        for (int t = 0; t < NT; ++t) {
            _mm256_store_ps(facc_mem[t][0], _mm256_setzero_ps());
            _mm256_store_ps(facc_mem[t][1], _mm256_setzero_ps());
        }
        for (int b = 0; b < n_blocks; ++b) {
            const uint32_t* bp = wb + (size_t) b * blk_w;
            prefetch_next(wb, bp, b, n_blocks, band, band_end, band_w, blk_w);
            const int b_off = b * kFitqHad;
            const int8_t* ap[NT];
            for (int t = 0; t < NT; ++t) ap[t] = a[t]->a + b_off;
            if constexpr (NT >= 4) {
                // Keep code compact at NT>=4 to avoid register spills and uop-cache pressure.
                alignas(32) __m256i blk[NT][8];
                for (int g = 0; g < 8; ++g) {
                    __m256i s[NT];
                    v4_run_group<NT, Mode, FBits, Kind, XorS8, TileGroup>(bp, W, tab, g, k0, k1, kOnes, ap, s);
                    for (int t = 0; t < NT; ++t) blk[t][g] = s[t];
                }
                for (int t = 0; t < NT; ++t) {
                    const __m256i q0 = quad_sum_i32(pair_sum_i32(blk[t][0], blk[t][1]),
                                                    pair_sum_i32(blk[t][2], blk[t][3]));
                    const __m256i q1 = quad_sum_i32(pair_sum_i32(blk[t][4], blk[t][5]),
                                                    pair_sum_i32(blk[t][6], blk[t][7]));
                    const __m256i ev = _mm256_permute2x128_si256(q0, q1, 0x20);
                    const __m256i od = _mm256_permute2x128_si256(q0, q1, 0x31);
                    const __m256i p0 = _mm256_unpacklo_epi32(ev, od);
                    const __m256i p1 = _mm256_unpackhi_epi32(ev, od);
                    const __m256i lo = _mm256_permute2x128_si256(p0, p1, 0x20);
                    const __m256i hi = _mm256_permute2x128_si256(p0, p1, 0x31);
                    const __m256 sb = _mm256_set1_ps(a[t]->scale[b]);
                    const __m256 f0 = _mm256_load_ps(facc_mem[t][0]);
                    const __m256 f1 = _mm256_load_ps(facc_mem[t][1]);
                    _mm256_store_ps(facc_mem[t][0], _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo), sb, f0));
                    _mm256_store_ps(facc_mem[t][1], _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), sb, f1));
                }
            } else {
                // Unroll 4 pairs explicitly: zero branches and zero uninitialized-variable warnings.
                alignas(32) __m256i q0_buf[NT];
                alignas(32) __m256i b_buf[NT];
                __m256i s0[NT], s1[NT];
                // Pair 0 (g=0, 1)
                v4_run_group<NT, Mode, FBits, Kind, XorS8, TileGroup>(bp, W, tab, 0, k0, k1, kOnes, ap, s0);
                v4_run_group<NT, Mode, FBits, Kind, XorS8, TileGroup>(bp, W, tab, 1, k0, k1, kOnes, ap, s1);
                for (int t = 0; t < NT; ++t) b_buf[t] = pair_sum_i32(s0[t], s1[t]);
                // Pair 1 (g=2, 3)
                v4_run_group<NT, Mode, FBits, Kind, XorS8, TileGroup>(bp, W, tab, 2, k0, k1, kOnes, ap, s0);
                v4_run_group<NT, Mode, FBits, Kind, XorS8, TileGroup>(bp, W, tab, 3, k0, k1, kOnes, ap, s1);
                for (int t = 0; t < NT; ++t) q0_buf[t] = quad_sum_i32(b_buf[t], pair_sum_i32(s0[t], s1[t]));
                // Pair 2 (g=4, 5)
                v4_run_group<NT, Mode, FBits, Kind, XorS8, TileGroup>(bp, W, tab, 4, k0, k1, kOnes, ap, s0);
                v4_run_group<NT, Mode, FBits, Kind, XorS8, TileGroup>(bp, W, tab, 5, k0, k1, kOnes, ap, s1);
                for (int t = 0; t < NT; ++t) b_buf[t] = pair_sum_i32(s0[t], s1[t]);
                // Pair 3 (g=6, 7)
                v4_run_group<NT, Mode, FBits, Kind, XorS8, TileGroup>(bp, W, tab, 6, k0, k1, kOnes, ap, s0);
                v4_run_group<NT, Mode, FBits, Kind, XorS8, TileGroup>(bp, W, tab, 7, k0, k1, kOnes, ap, s1);
                for (int t = 0; t < NT; ++t) {
                    const __m256i q0 = q0_buf[t];
                    const __m256i q1 = quad_sum_i32(b_buf[t], pair_sum_i32(s0[t], s1[t]));
                    const __m256i ev = _mm256_permute2x128_si256(q0, q1, 0x20);
                    const __m256i od = _mm256_permute2x128_si256(q0, q1, 0x31);
                    const __m256i p0 = _mm256_unpacklo_epi32(ev, od);
                    const __m256i p1 = _mm256_unpackhi_epi32(ev, od);
                    const __m256i lo = _mm256_permute2x128_si256(p0, p1, 0x20);
                    const __m256i hi = _mm256_permute2x128_si256(p0, p1, 0x31);
                    const __m256 sb = _mm256_set1_ps(a[t]->scale[b]);
                    const __m256 f0 = _mm256_load_ps(facc_mem[t][0]);
                    const __m256 f1 = _mm256_load_ps(facc_mem[t][1]);
                    _mm256_store_ps(facc_mem[t][0], _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo), sb, f0));
                    _mm256_store_ps(facc_mem[t][1], _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), sb, f1));
                }
            }
        }
        const int r_base = band * 16;
        const __m256 sc0 = _mm256_mul_ps(_mm256_loadu_ps(s_row + r_base), kUnit);
        const __m256 sc1 = _mm256_mul_ps(_mm256_loadu_ps(s_row + r_base + 8), kUnit);
        for (int t = 0; t < NT; ++t) {
            const __m256 bt = _mm256_set1_ps(a[t]->bias_term);
            const __m256 f0 = _mm256_load_ps(facc_mem[t][0]);
            const __m256 f1 = _mm256_load_ps(facc_mem[t][1]);
            _mm256_storeu_ps(out[t] + r_base, _mm256_mul_ps(sc0, _mm256_fmadd_ps(kNegC, bt, f0)));
            _mm256_storeu_ps(out[t] + r_base + 8, _mm256_mul_ps(sc1, _mm256_fmadd_ps(kNegC, bt, f1)));
        }
    }
}

// Double-width V=8 kernel: decodes 8 steps (4 rows) per AVX2 extract+mul across 4 double-groups.
template<int NT, int Mode, int Kind, int TileGroup, bool Wrap>
BASALT_FORCEINLINE void v8_group_tiles(const uint32_t* bp, int W, int wc, int base, __m256i sh_hi, __m256i sh_lo,
                                       __m256i shl, __m256i shr, __m256i k0, __m256i k1, __m256i kOnes,
                                       const int8_t* const (&ap)[NT], __m256i (&sum_lo)[NT],
                                       __m256i (&sum_hi)[NT]) noexcept {
    const __m256i k0F = _mm256_set1_epi32(0x0F0F0F0Fu);
    const uint32_t* tp = bp;
    for (int tk = 0; tk < 8; tk += TileGroup) {
        __m256i p_lo[NT], p_hi[NT];
        for (int t = 0; t < NT; ++t) p_lo[t] = p_hi[t] = _mm256_setzero_si256();
        for (int s = 0; s < TileGroup; ++s, tp += W) {
            const __m256i st = extract_st<Kind, Wrap>(tp, wc, base, sh_hi, sh_lo, shl, shr);
            const __m256i A = _mm256_mullo_epi32(st, k0);
            __m256i w0, w1;
            if constexpr (Mode == kFitqModeU4V8) {
                w0 = _mm256_and_si256(A, k0F);
                w1 = _mm256_and_si256(_mm256_srli_epi32(A, 4), k0F);
            } else {
                const __m256i Bw = _mm256_mullo_epi32(st, k1);
                w0 = q2_bytes(A, k0F);
                w1 = q2_bytes(Bw, k0F);
            }
            const __m256i u_lo = _mm256_unpacklo_epi32(w0, w1);  // [row 4g+0 | row 4g+2]
            const __m256i u_hi = _mm256_unpackhi_epi32(w0, w1);  // [row 4g+1 | row 4g+3]
            for (int t = 0; t < NT; ++t) {
                const __m256i av = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(ap[t] + (tk + s) * 16)));
                p_lo[t] = _mm256_add_epi16(p_lo[t], _mm256_maddubs_epi16(u_lo, av));
                p_hi[t] = _mm256_add_epi16(p_hi[t], _mm256_maddubs_epi16(u_hi, av));
            }
        }
        for (int t = 0; t < NT; ++t) {
            sum_lo[t] = _mm256_add_epi32(sum_lo[t], _mm256_madd_epi16(p_lo[t], kOnes));
            sum_hi[t] = _mm256_add_epi32(sum_hi[t], _mm256_madd_epi16(p_hi[t], kOnes));
        }
    }
}

template<int NT, int Mode, int Kind, int TileGroup>
void run_v8_nt(int W, const uint32_t* w, const float* s_row, float unit, float c_eff, int n_in,
               const FitqAct* const* a, float* const* out, int r0, int r1, const Shuf4Tab& tab) {
    const int n_blocks = n_in / kFitqHad;
    const int kt_n = n_in / 16;
    const size_t band_w = (size_t) kt_n * (size_t) W;
    const size_t blk_w = (size_t) 8 * (size_t) W;
    const __m256i kOnes = _mm256_set1_epi16(1);
    const __m256 kUnit = _mm256_set1_ps(unit);
    const __m256 kNegC = _mm256_set1_ps(-c_eff);
    const __m256i k0 = _mm256_setr_epi32((int) kFitqK0[0], (int) kFitqK0[1], (int) kFitqK0[2], (int) kFitqK0[3],
                                         (int) kFitqK0[0], (int) kFitqK0[1], (int) kFitqK0[2], (int) kFitqK0[3]);
    const __m256i k1 = _mm256_setr_epi32((int) kFitqK1[0], (int) kFitqK1[1], (int) kFitqK1[2], (int) kFitqK1[3],
                                         (int) kFitqK1[0], (int) kFitqK1[1], (int) kFitqK1[2], (int) kFitqK1[3]);
    const int band_end = r1 / 16;
    for (int band = r0 / 16; band < band_end; ++band) {
        const uint32_t* wb = w + (size_t) band * band_w;
        __m256 facc[NT][2];
        for (int t = 0; t < NT; ++t) facc[t][0] = facc[t][1] = _mm256_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const uint32_t* bp = wb + (size_t) b * blk_w;
            prefetch_next(wb, bp, b, n_blocks, band, band_end, band_w, blk_w);
            const int b_off = b * kFitqHad;
            const int8_t* ap[NT];
            for (int t = 0; t < NT; ++t) ap[t] = a[t]->a + b_off;
            auto run_v8_group = [&](int gg, __m256i (&sum_lo)[NT], __m256i (&sum_hi)[NT]) noexcept {
                const Shuf4Group& sg = tab.g[gg];
                const __m256i sh_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(sg.shuf_hi));
                const __m256i sh_lo = (Kind == kExtShift32)
                    ? _mm256_load_si256(reinterpret_cast<const __m256i*>(sg.shuf_lo))
                    : _mm256_setzero_si256();
                const __m256i shl = (Kind == kExtByte32)
                    ? _mm256_setzero_si256()
                    : _mm256_load_si256(reinterpret_cast<const __m256i*>(sg.shl));
                const __m256i shr = (Kind == kExtShift32)
                    ? _mm256_load_si256(reinterpret_cast<const __m256i*>(sg.shr))
                    : _mm256_setzero_si256();
                for (int t = 0; t < NT; ++t) sum_lo[t] = sum_hi[t] = _mm256_setzero_si256();
                if (gg == 0) {
                    v8_group_tiles<NT, Mode, Kind, TileGroup, true>(
                        bp, W, tab.wc, sg.base, sh_hi, sh_lo, shl, shr, k0, k1, kOnes, ap, sum_lo, sum_hi);
                } else {
                    v8_group_tiles<NT, Mode, Kind, TileGroup, false>(
                        bp, W, tab.wc, sg.base, sh_hi, sh_lo, shl, shr, k0, k1, kOnes, ap, sum_lo, sum_hi);
                }
            };
            for (int half = 0; half < 2; ++half) {
                __m256i slo0[NT], shi0[NT], slo1[NT], shi1[NT];
                run_v8_group(2 * half, slo0, shi0);
                run_v8_group(2 * half + 1, slo1, shi1);
                for (int t = 0; t < NT; ++t) {
                    const __m256i a_even = pair_sum_i32(slo0[t], shi0[t]);
                    const __m256i a_odd = pair_sum_i32(slo1[t], shi1[t]);
                    const __m256i q = quad_sum_i32(a_even, a_odd);
                    const __m128i ql = _mm256_castsi256_si128(q);
                    const __m128i qh = _mm256_extracti128_si256(q, 1);
                    const __m256i row8 = _mm256_set_m128i(_mm_unpackhi_epi64(ql, qh), _mm_unpacklo_epi64(ql, qh));
                    const __m256 sb = _mm256_set1_ps(a[t]->scale[b]);
                    facc[t][half] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(row8), sb, facc[t][half]);
                }
            }
        }
        const int r_base = band * 16;
        const __m256 sc0 = _mm256_mul_ps(_mm256_loadu_ps(s_row + r_base), kUnit);
        const __m256 sc1 = _mm256_mul_ps(_mm256_loadu_ps(s_row + r_base + 8), kUnit);
        for (int t = 0; t < NT; ++t) {
            const __m256 bt = _mm256_set1_ps(a[t]->bias_term);
            _mm256_storeu_ps(out[t] + r_base, _mm256_mul_ps(sc0, _mm256_fmadd_ps(kNegC, bt, facc[t][0])));
            _mm256_storeu_ps(out[t] + r_base + 8, _mm256_mul_ps(sc1, _mm256_fmadd_ps(kNegC, bt, facc[t][1])));
        }
    }
}

// Full 256-bit AVX2 V=16 kernel (fq0p5, fq0p75): decodes 8 rows per AVX2 extract+mul.
// Max int16 accumulator across all 8 tiles = 8 * 4 * 2 * 3 * 127 = 24,384 < 32,767.
template<int NT, int Mode, int Kind, bool Wrap>
BASALT_FORCEINLINE void v16_half_tiles(const uint32_t* bp, int W, int wc, int base, __m256i sh_hi, __m256i sh_lo,
                                       __m256i shl, __m256i shr, __m256i k0, __m256i kOnes,
                                       const int8_t* const (&ap)[NT], __m256i (&row8)[NT]) noexcept {
    const __m256i k03 = _mm256_set1_epi32(0x03030303u);
    const __m256i k55 = _mm256_set1_epi32(0x55555555u);
    __m256i acc16[NT];
    for (int t = 0; t < NT; ++t) acc16[t] = _mm256_setzero_si256();
    const uint32_t* tp = bp;
    for (int tk = 0; tk < 8; ++tk, tp += W) {
        const __m256i st = extract_st<Kind, Wrap>(tp, wc, base, sh_hi, sh_lo, shl, shr);
        __m256i A = _mm256_mullo_epi32(st, k0);
        if constexpr (Mode == kFitqModeV16Tern) {
            A = _mm256_sub_epi32(A, _mm256_and_si256(_mm256_srli_epi32(A, 1), k55));
        }
        const __m256i d0 = _mm256_and_si256(A, k03);
        const __m256i d1 = _mm256_and_si256(_mm256_srli_epi32(A, 2), k03);
        const __m256i d2 = _mm256_and_si256(_mm256_srli_epi32(A, 4), k03);
        const __m256i d3 = _mm256_and_si256(_mm256_srli_epi32(A, 6), k03);
        for (int t = 0; t < NT; ++t) {
            const int32_t* ap4 = reinterpret_cast<const int32_t*>(ap[t] + tk * 16);
            __m256i s = _mm256_maddubs_epi16(d0, _mm256_set1_epi32(ap4[0]));
            s = _mm256_add_epi16(s, _mm256_maddubs_epi16(d1, _mm256_set1_epi32(ap4[1])));
            s = _mm256_add_epi16(s, _mm256_maddubs_epi16(d2, _mm256_set1_epi32(ap4[2])));
            s = _mm256_add_epi16(s, _mm256_maddubs_epi16(d3, _mm256_set1_epi32(ap4[3])));
            acc16[t] = _mm256_add_epi16(acc16[t], s);
        }
    }
    for (int t = 0; t < NT; ++t) row8[t] = _mm256_madd_epi16(acc16[t], kOnes);
}

template<int NT, int Mode, int Kind>
void run_v16_nt(int W, const uint32_t* w, const float* s_row, float unit, float c_eff, int n_in,
                const FitqAct* const* a, float* const* out, int r0, int r1, const Shuf4Tab& tab) {
    const int n_blocks = n_in / kFitqHad;
    const int kt_n = n_in / 16;
    const size_t band_w = (size_t) kt_n * (size_t) W;
    const size_t blk_w = (size_t) 8 * (size_t) W;
    const __m256i kOnes = _mm256_set1_epi16(1);
    const __m256 kUnit = _mm256_set1_ps(unit);
    const __m256 kNegC = _mm256_set1_ps(-c_eff);
    const __m256i k0 = _mm256_setr_epi32((int) kFitqK0[0], (int) kFitqK0[1], (int) kFitqK0[2], (int) kFitqK0[3],
                                         (int) kFitqK0[0], (int) kFitqK0[1], (int) kFitqK0[2], (int) kFitqK0[3]);
    const int band_end = r1 / 16;
    for (int band = r0 / 16; band < band_end; ++band) {
        const uint32_t* wb = w + (size_t) band * band_w;
        __m256 facc[NT][2];
        for (int t = 0; t < NT; ++t) facc[t][0] = facc[t][1] = _mm256_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const uint32_t* bp = wb + (size_t) b * blk_w;
            prefetch_next(wb, bp, b, n_blocks, band, band_end, band_w, blk_w);
            const int b_off = b * kFitqHad;
            const int8_t* ap[NT];
            for (int t = 0; t < NT; ++t) ap[t] = a[t]->a + b_off;
            for (int hh = 0; hh < 2; ++hh) {
                const Shuf4Group& sg = tab.g[hh];
                const __m256i sh_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(sg.shuf_hi));
                const __m256i sh_lo = (Kind == kExtShift32)
                    ? _mm256_load_si256(reinterpret_cast<const __m256i*>(sg.shuf_lo))
                    : _mm256_setzero_si256();
                const __m256i shl = (Kind == kExtByte32)
                    ? _mm256_setzero_si256()
                    : _mm256_load_si256(reinterpret_cast<const __m256i*>(sg.shl));
                const __m256i shr = (Kind == kExtShift32)
                    ? _mm256_load_si256(reinterpret_cast<const __m256i*>(sg.shr))
                    : _mm256_setzero_si256();
                __m256i row8[NT];
                if (sg.wrap) {
                    v16_half_tiles<NT, Mode, Kind, true>(
                        bp, W, tab.wc, sg.base, sh_hi, sh_lo, shl, shr, k0, kOnes, ap, row8);
                } else {
                    v16_half_tiles<NT, Mode, Kind, false>(
                        bp, W, tab.wc, sg.base, sh_hi, sh_lo, shl, shr, k0, kOnes, ap, row8);
                }
                for (int t = 0; t < NT; ++t) {
                    const __m256 sb = _mm256_set1_ps(a[t]->scale[b]);
                    facc[t][hh] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(row8[t]), sb, facc[t][hh]);
                }
            }
        }
        const int r_base = band * 16;
        const __m256 sc0 = _mm256_mul_ps(_mm256_loadu_ps(s_row + r_base), kUnit);
        const __m256 sc1 = _mm256_mul_ps(_mm256_loadu_ps(s_row + r_base + 8), kUnit);
        for (int t = 0; t < NT; ++t) {
            const __m256 bt = _mm256_set1_ps(a[t]->bias_term);
            _mm256_storeu_ps(out[t] + r_base, _mm256_mul_ps(sc0, _mm256_fmadd_ps(kNegC, bt, facc[t][0])));
            _mm256_storeu_ps(out[t] + r_base + 8, _mm256_mul_ps(sc1, _mm256_fmadd_ps(kNegC, bt, facc[t][1])));
        }
    }
}

template<typename Fn>
void dispatch_chunks(int nt, Fn&& fn) {
    if (nt == 1) return fn(std::integral_constant<int, 1>{}, 0);
    if (nt == 2) return fn(std::integral_constant<int, 2>{}, 0);
    if (nt == 3) return fn(std::integral_constant<int, 3>{}, 0);
    if (nt == 4) return fn(std::integral_constant<int, 4>{}, 0);
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int chunk = std::min(4, nt - t0);
        if (chunk == 4) fn(std::integral_constant<int, 4>{}, t0);
        else if (chunk == 3) fn(std::integral_constant<int, 3>{}, t0);
        else if (chunk == 2) fn(std::integral_constant<int, 2>{}, t0);
        else fn(std::integral_constant<int, 1>{}, t0);
    }
}

template<int Mode, int FBits, int Kind, bool XorS8, int TileGroup = 2>
void dispatch_v4(int nt, int W, const uint32_t* w, const float* s_row, float unit, float c_eff, int n_in,
                 const FitqAct* const* a, float* const* out, int r0, int r1, const Shuf4Tab& tab) {
    dispatch_chunks(nt, [&](auto tag, int t0) {
        constexpr int NT = decltype(tag)::value;
        run_v4_nt<NT, Mode, FBits, Kind, XorS8, TileGroup>(W, w, s_row, unit, c_eff, n_in, a + t0, out + t0, r0, r1, tab);
    });
}

template<int Mode, int Kind, int TileGroup>
void dispatch_v8(int nt, int W, const uint32_t* w, const float* s_row, float unit, float c_eff, int n_in,
                 const FitqAct* const* a, float* const* out, int r0, int r1, const Shuf4Tab& tab) {
    dispatch_chunks(nt, [&](auto tag, int t0) {
        constexpr int NT = decltype(tag)::value;
        run_v8_nt<NT, Mode, Kind, TileGroup>(W, w, s_row, unit, c_eff, n_in, a + t0, out + t0, r0, r1, tab);
    });
}

template<int Mode, int Kind>
void dispatch_v16(int nt, int W, const uint32_t* w, const float* s_row, float unit, float c_eff, int n_in,
                  const FitqAct* const* a, float* const* out, int r0, int r1, const Shuf4Tab& tab) {
    dispatch_chunks(nt, [&](auto tag, int t0) {
        constexpr int NT = decltype(tag)::value;
        run_v16_nt<NT, Mode, Kind>(W, w, s_row, unit, c_eff, n_in, a + t0, out + t0, r0, r1, tab);
    });
}

}  // namespace

void prep_blocks_avx2(const float* x, const uint32_t* sign_in, int b0, int b1, FitqAct& a) {
    __m256 r[16];
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFFu));
    const __m256 vmin = _mm256_set1_ps(-127.0f), vmax = _mm256_set1_ps(127.0f);
    for (int b = b0; b < b1; ++b) {
        const int off = b * kFitqHad;
        if (sign_in) {
            const uint32_t* sp = sign_in + (off >> 5);
            for (int i = 0; i < 16; ++i) {
                r[i] = _mm256_loadu_ps(x + off + i * 8);
                apply_signs_8(r[i], (sp[i >> 2] >> ((i & 3) * 8)) & 0xFFu);
            }
            fwht128_avx2(r);
        } else {
            for (int i = 0; i < 16; ++i) r[i] = _mm256_loadu_ps(x + off + i * 8);
        }
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < 16; ++i) mx = _mm256_max_ps(mx, _mm256_and_ps(r[i], abs_mask));
        float amax = hmax_f32_avx2(mx);
        if (amax < 1e-8f) amax = 1e-8f;
        const __m256 s_inv = _mm256_set1_ps(127.0f / amax);
        const float sc = amax / 127.0f;
        __m256i sa_v = _mm256_setzero_si256();
        alignas(32) int8_t tmp[kFitqHad];
        for (int i = 0; i < 16; ++i) {
            __m256 qf = _mm256_round_ps(_mm256_mul_ps(r[i], s_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            qf = _mm256_max_ps(vmin, _mm256_min_ps(vmax, qf));
            const __m256i qi = _mm256_cvtps_epi32(qf);
            sa_v = _mm256_add_epi32(sa_v, qi);
            const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(tmp + i * 8), _mm_packs_epi16(p16, p16));
        }
        std::memcpy(a.a + off, tmp, kFitqHad);
        a.scale[b] = sc;
        a.sum_a[b] = hsum_i32_avx2(sa_v);
    }
}

void rows_avx2(int type, const uint8_t* w, const float* s_row, float unit, int n_in, const FitqAct* const* a, int nt,
               float* const* out, int r0, int r1) {
    const float c_eff = fitq_c_eff(type);
    if (type == kFitqPlain8) {
        const int n_blocks = n_in / kFitqHad;
        const __m256i kOnes = _mm256_set1_epi16(1), kXor = _mm256_set1_epi8((char) 0x80u);
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + (size_t) r * (size_t) n_in;
            float acc[kFitqMaxTokens] = {};
            for (int b = 0; b < n_blocks; ++b) {
                const int off = b * kFitqHad;
                __m256i sum[kFitqMaxTokens];
                for (int t = 0; t < nt; ++t) sum[t] = _mm256_setzero_si256();
                for (int k = 0; k < kFitqHad; k += 32) {
                    const __m256i qs = _mm256_xor_si256(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + off + k)), kXor);
                    const __m256i qa = _mm256_abs_epi8(qs);
                    for (int t = 0; t < nt; ++t) {
                        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[t]->a + off + k));
                        sum[t] = _mm256_add_epi32(
                            sum[t], _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(av, qs)), kOnes));
                    }
                }
                for (int t = 0; t < nt; ++t) acc[t] = std::fmaf((float) hsum_i32_avx2(sum[t]), a[t]->scale[b], acc[t]);
            }
            const float sc = s_row[r] * unit;
            for (int t = 0; t < nt; ++t) out[t][r] = sc * std::fmaf(-c_eff, a[t]->bias_term, acc[t]);
        }
        return;
    }
    const int idx = fitq_code_index(type);
    const FitqCodeDesc& c = kFitqCodes[idx];
    const Shuf4Tab& tab = shuf4_tab(idx);
    const uint32_t* wu = reinterpret_cast<const uint32_t*>(w);
    switch (idx) {
        case 0:  return dispatch_v16<kFitqModeV16Lin, kExtByte32>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 1:  return dispatch_v16<kFitqModeV16Tern, kExtShift32>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 2:  return dispatch_v8<kFitqModeU4V8, kExtByte32, 8>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 3:
        case 4:  return dispatch_v8<kFitqModeQ2, kExtShift32, 4>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 5:  return dispatch_v4<kFitqModeQ2, 0, kExtShift32, false, 4>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 6:  return dispatch_v4<kFitqModeQ3, 0, kExtByte32, false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 7:  return dispatch_v4<kFitqModeQ3, 0, kExtShift32, false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 8:  return dispatch_v4<kFitqModeQ2, 1, kExtByte32, false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 9:  return dispatch_v4<kFitqModeQ2, 2, kExtShift24, false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 10: return dispatch_v4<kFitqModeQ3, 2, kExtByte32, false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 11: return dispatch_v4<kFitqModeQ3, 2, kExtShift32, false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 12: return dispatch_v4<kFitqModeQ3, 3, kExtByte32, true>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 13: return dispatch_v4<kFitqModeQ3, 4, kExtShift24, true>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        default: return dispatch_v4<kFitqModeQ4, 4, kExtByte32, true>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
    }
}

void finish_avx2(float* v, const uint32_t* sign_out, int r0, int r1) {
    __m256 r[16];
    for (int off = r0; off < r1; off += kFitqHad) {
        for (int i = 0; i < 16; ++i) r[i] = _mm256_loadu_ps(v + off + i * 8);
        fwht128_avx2(r);
        if (sign_out) {
            const uint32_t* sp = sign_out + (off >> 5);
            for (int i = 0; i < 16; ++i) {
                apply_signs_8(r[i], (sp[i >> 2] >> ((i & 3) * 8)) & 0xFFu);
                _mm256_storeu_ps(v + off + i * 8, r[i]);
            }
        } else {
            for (int i = 0; i < 16; ++i) _mm256_storeu_ps(v + off + i * 8, r[i]);
        }
    }
}

}  // namespace basalt::kernels::cpu::fitq_detail
