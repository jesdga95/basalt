// Integer alignment for a 32-column mixed dot. Keep the accumulator between blocks in FP32 encoding.
#include "models/mistral5/prompt_mixed.hpp"
#include "../../kernels/cpu/sectors/planes.hpp"
#include <immintrin.h>
#include <cstdint>
#include <bit>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cassert>

namespace basalt::models::mistral5 {
namespace {
using I = __m512i;
using Bits = uint32_t;
struct alignas(64) Tile {
    I upper, lower, exp;
    int scale, maxpow;
    bool any;
};
static inline bool prepare(Tile& t, const uint8_t* code, int scale) {
    int16_t hi[32], lo[32], exp[32];
    int maxpow = -128;
    // In units of 2^-9 each finite E4M3 value is an integer. Two signed words hold
    // the high part and three low bits so both dot products can use word multiplies.
    for (int i = 0; i < 32; ++i) {
        const auto c = code[(i >> 1) + 16 * (i & 1)];
        if ((c & 127) == 127)
            return false;
        int e = (c & 127) >> 3;
        int v = ((c & 7) + (e ? 8 : 0)) << std::max(e - 1, 0);
        if (c & 128)
            v = -v;
        hi[i] = int16_t(v >> 3);
        lo[i] = int16_t(v & 7);
        exp[i] = v ? std::max(3, int((c & 0x7f) >> 3) + 2) : -128;
        maxpow = std::max(maxpow, int(exp[i]));
    }
    t.upper = _mm512_loadu_si512(hi);
    t.lower = _mm512_loadu_si512(lo);
    t.exp = _mm512_loadu_si512(exp);
    t.scale = scale - 264;
    t.maxpow = maxpow;
    t.any = maxpow >= 0;
    // Zero blocks have no contribution and can have an all-zero scale byte.
    return !t.any || (scale > 0 && scale < 255);
}
inline I unpack(const uint8_t* p) {
    __m256i w = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    return _mm512_cvtepu8_epi16(_mm256_or_si256(w, _mm256_slli_epi16(w, 4)));
}
// Weight codes in units of 2^-1. The index tables repeat across the unused high index bit.
alignas(64) inline constexpr int16_t weights[32] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                                    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
alignas(64) inline constexpr int16_t powers[32] = {-128, 1, 1, 1, 2, 2, 3, 3, -128, 1, 1, 1, 2, 2, 3, 3,
                                                   -128, 1, 1, 1, 2, 2, 3, 3, -128, 1, 1, 1, 2, 2, 3, 3};
inline int dot(const Tile& t, I ws) {
    I vals = _mm512_slli_epi32(_mm512_madd_epi16(t.upper, ws), 3);
    return _mm512_reduce_add_epi32(_mm512_dpwssd_epi32(vals, t.lower, ws));
}
inline int truncated(const Tile& t, I ws, int d) {
    if (d >= 22)
        return 0;
    auto product = [&](__m256i wi, __m256i high, __m256i low) {
        const I a = _mm512_or_si512(_mm512_slli_epi32(_mm512_cvtepi16_epi32(high), 3), _mm512_cvtepu16_epi32(low));
        const I p = _mm512_mullo_epi32(a, _mm512_cvtepi16_epi32(wi));
        const I bias = _mm512_srli_epi32(p, 31);
        const I v = _mm512_mask_add_epi32(p, _mm512_test_epi32_mask(bias, bias), p, _mm512_set1_epi32((1 << d) - 1));
        return _mm512_sra_epi32(v, _mm_cvtsi32_si128(d));
    };
    I x = product(_mm512_castsi512_si256(ws), _mm512_castsi512_si256(t.upper), _mm512_castsi512_si256(t.lower));
    I y = product(_mm512_extracti64x4_epi64(ws, 1), _mm512_extracti64x4_epi64(t.upper, 1),
                  _mm512_extracti64x4_epi64(t.lower, 1));
    return _mm512_reduce_add_epi32(_mm512_add_epi32(x, y));
}
inline int largest(const Tile& t, I idx) {
    I e = _mm512_add_epi16(t.exp, _mm512_permutexvar_epi16(idx, _mm512_load_si512(powers)));
    I l = _mm512_srai_epi32(_mm512_slli_epi32(e, 16), 16), h = _mm512_srai_epi32(e, 16);
    return _mm512_reduce_max_epi32(_mm512_max_epi32(l, h));
}
// Precondition: all scales and intermediate results are finite, in normal range or exact zero.
// Refuse outside this envelope and let the original path handle that complete pair.
inline Bits pack(int64_t v, int e, bool& valid) {
    if (!v)
        return 0;
    uint64_t u = uint64_t(v < 0 ? -v : v);
    int bit = int(std::bit_width(u)) - 1;
    int pos = bit + e + 127;
    if ((unsigned) (pos - 1) >= 254u) [[unlikely]] {
        valid = false;
        return 0;
    }
    uint32_t raw = uint32_t((u << (63 - bit)) >> 40);
    return (uint32_t(pos - 1) << 23) + raw + (v < 0 ? 0x80000000u : 0u);
}
// Read the eight four-input groups for one row. The MMA emulator pairs
// coordinates i and i + 16 in each word. Both index tables repeat after 16.
inline I sector_values(const uint8_t* p, int row) {
    const __m256i pos = _mm256_setr_epi32(0, 64, 128, 192, 256, 320, 384, 448);
    // Gather aligned words so the final pair cannot cross the end of the plane.
    const auto* base = reinterpret_cast<const int*>(p - ((row & 8) >> 2));
    const __m256i lo = _mm256_i32gather_epi32(base, pos, 1);
    const __m256i hi = _mm256_i32gather_epi32(base + 128, pos, 1);
    __m256i w = (row & 8) ? _mm256_blend_epi16(_mm256_srli_epi32(lo, 16), hi, 0xaa)
                          : _mm256_blend_epi16(lo, _mm256_slli_epi32(hi, 16), 0xaa);
    if (row & 16) w = _mm256_srli_epi16(w, 4);
    const __m128i a = _mm256_castsi256_si128(w), b = _mm256_extracti128_si256(w, 1);
    return _mm512_cvtepu8_epi16(_mm256_set_m128i(_mm_unpackhi_epi8(a, b), _mm_unpacklo_epi8(a, b)));
}
template<bool Sectors = false>
inline Bits fma32(Bits c, const Tile& x, const uint8_t* w, bool& valid, int row = 0, int b = 0) {
    if (!x.any)
        return c;
    using namespace kernels::cpu::sectors;
    const uint8_t* src = Sectors ? stripe(w, row, b) : w;
    const uint8_t e = Sectors ? power(src, row, b) : w[0];
    const int scale = x.scale + e;
    // Check the actual product quantum. In integer units every nonzero contribution is
    // at least 2^-126. Even 4096 same-sign terms stay below 2^(22 + 12 + 90).
    if (static_cast<unsigned>(scale + 126) > 216u || e == 0 || e == 255) [[unlikely]] {
        valid = false;
        return c;
    }
    I idx = Sectors ? sector_values(word(src, row, b), row) : unpack(w + 1);
    I vals = _mm512_permutexvar_epi16(idx, _mm512_load_si512(weights));
    if ((c & 0x7fffffffu) == 0)
        return pack(dot(x, vals), scale, valid);
    int ec = int((c >> 23) & 255u) - 127 - scale;
    // Align at the largest sum of input exponents or the running accumulator.
    // Keep 25 fractional bits, truncating each aligned contribution toward zero.
    // The largest input product exponent is 20 in these integer units. Only
    // a larger accumulator can require truncating individual products.
    int delta = ec - 25;
    int cm = int((c & 0x7fffffu) + 0x800000u) << 2;
    int64_t p;
    if (delta > 0) [[unlikely]] {
        p = truncated(x, vals, delta);
    } else {
        const int g = dot(x, vals);
        // If the accumulator has at least two spare bits the exact product
        // exponent cannot influence the sum. Otherwise account for cancellation.
        if (ec < x.maxpow + 1) [[unlikely]] {
            const int top = largest(x, idx);
            if (top < 0)
                return c;
            const int gap = std::max(top - ec, 0);
            cm >>= std::min(gap, 26);
            delta += gap;
        }
        if (g == 0)
            p = 0;
        else {
            assert(delta <= 0 && delta >= -21);
            p = int64_t(g) * (int64_t(1) << -delta);
        }
    }
    p += (c >> 31) ? -cm : cm;
    return pack(p, scale + delta, valid);
}
template <int K, bool Sectors = false> bool multiply(const uint8_t* w, const uint8_t* code, const uint8_t* scales, float* dst, int rows) {
    constexpr int blocks = K / 32;
    alignas(64) Tile t[blocks];
    for (int b = 0; b < blocks; ++b)
        if (!prepare(t[b], code + 32 * b, scales[b]))
            return false;
    bool valid = true;
    for (int n = 0; n < rows; ++n) {
        Bits c = 0;
        for (int b = 0; b < blocks; ++b) {
            c = fma32<Sectors>(c, t[b], w, valid, n, b);
            if constexpr (!Sectors) w += 17;
        }
        dst[n] = std::bit_cast<float>(c);
    }
    return valid;
}
inline unsigned locate(const uint32_t* limits, uint32_t bits) {
    unsigned i = 0;
    for (unsigned bit = 64; bit; bit >>= 1)
        if (limits[i + bit] <= bits)
            i += bit;
    return i;
}
inline void threshold(const PromptCuts& cuts, const float* x, int n, uint8_t* codes, uint8_t* scales) {
    for (int j = 0; j < n; j += 32) {
        uint32_t block[32], largest = 0;
        for (int i = 0; i < 32; ++i) {
            uint32_t t = std::bit_cast<uint32_t>(x[j + i]);
            block[i] = (t & 0x80000000u) ? 0 : t;
            largest = std::max(largest, block[i]);
        }
        unsigned s = locate(cuts.scale, largest);
        scales[j >> 5] = uint8_t(s);
        for (int i = 0; i < 32; ++i)
            codes[j + i] = uint8_t(locate(cuts.value[s], block[i]));
    }
}

} // namespace

bool prompt_pair(const PromptCuts& cuts, const uint8_t* weights, const uint8_t* act, const uint8_t* scales,
                 float* out, bool down_sectors) {
    constexpr int latent = 768, hidden = 4096, plane = latent * hidden / 32 * 17;
    alignas(64) float up[hidden];
    alignas(64) uint8_t codes[hidden], next[hidden / 32];
    if (!multiply<latent>(weights, act, scales, up, hidden))
        return false;
    threshold(cuts, up, hidden, codes, next);
    if (down_sectors) return multiply<hidden, true>(weights + plane, codes, next, out, latent);
    return multiply<hidden>(weights + plane, codes, next, out, latent);
}

} // namespace basalt::models::mistral5
