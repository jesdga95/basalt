// MXFP4 x Q8_0. The input belongs to one ReLU-squared row. No predicted masks.
#pragma once
#include <immintrin.h>
#include "planes.hpp"
#include <algorithm>
#include <bit>
namespace basalt::kernels::cpu::sectors {
inline void store(uint8_t* p, __m256i x) {
    const auto low = _mm256_castsi256_si128(x);
    const auto high = _mm256_extracti128_si256(x, 1);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p), low);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p + 512), _mm_srli_si128(low, 8));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p + 256), high);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p + 768), _mm_srli_si128(high, 8));
}
// Rearrange all nibbles even if an exponent falls outside the fast path. The
// caller can then undo the whole operation without a second copy of the model.
bool arrange(uint8_t* plane) {
    alignas(64) uint8_t tmp[kTile];
    int outside = 0;
    const __m128i lo = _mm_set1_epi8(15);
    for (int tile = 0; tile < kTiles; ++tile, plane += kTile) {
        for (int b = 0; b < 128; ++b) {
            uint8_t* lane = tmp + (b & 1) * kParity;
            uint8_t* scale = lane + (b >> 1) * 64;
            uint8_t* qs = lane + 4096 + (b >> 1) * 1024;
            for (int t = 0; t < 32; t += 4) {
                __m256i x[4];
                for (int i = 0; i < 4; ++i) {
                    const int r = (t & 16) * 2 + ((t + i) & 15) / 2 + 8 * (i & 1);
                    const uint8_t* p = plane + r * kStride + 17 * b;
                    const uint8_t* q = p + 16 * kStride;
                    scale[r] = *p;
                    scale[r + 16] = *q;
                    outside |= unsigned(*p - 48) > 122u;
                    outside |= unsigned(*q - 48) > 122u;
                    __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 1));
                    __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 1));
                    __m128i even = _mm_or_si128(_mm_and_si128(lo, a), _mm_andnot_si128(lo, _mm_slli_epi16(d, 4)));
                    __m128i odd = _mm_or_si128(_mm_and_si128(lo, _mm_srli_epi16(a, 4)), _mm_andnot_si128(lo, d));
                    x[i] = _mm256_set_m128i(odd, even);
                }
                __m256i t0 = _mm256_unpacklo_epi16(x[0], x[1]), t1 = _mm256_unpackhi_epi16(x[0], x[1]);
                __m256i t2 = _mm256_unpacklo_epi16(x[2], x[3]), t3 = _mm256_unpackhi_epi16(x[2], x[3]);
                store(qs + 2 * t,       _mm256_unpacklo_epi32(t0, t2));
                store(qs + 2 * t + 64,  _mm256_unpackhi_epi32(t0, t2));
                store(qs + 2 * t + 128, _mm256_unpacklo_epi32(t1, t3));
                store(qs + 2 * t + 192, _mm256_unpackhi_epi32(t1, t3));
            }
        }
        std::memcpy(plane, tmp, kTile);
    }
    return outside == 0;
}

// Each parity has eight independent dot lanes. Preserve the increasing order
// of nonzero terms in every lane. Reuse the same address after a skipped term.
// A half scale is either zero or a normal float in [2^-24,4]. The checked
// resident E8M0 range [48,170] keeps all nonzero products and sums normal.
// Zero scales can occur even with nonzero bytes after underflow.
void prepare(const uint8_t* input, Plan& p) {
    uint32_t signs = 0;
    p.valid = false;
    for (int a = 0; a < 2; ++a) {
        int used[8] = {};
        for (unsigned k = 0; k < 64; ++k) {
            const uint8_t* b = input + kQ8Bytes * (2 * k + a);
            uint16_t d;
            std::memcpy(&d, b, sizeof d);
            if (d == 0) continue;
            if (d > 0x4400u) return;
            uint32_t adjust = std::bit_cast<uint32_t>(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d)))) - (128u << 23);
            // Visit only nonzero four-byte groups in the current block. The lane
            // order within each parity, including each repeated address, is unchanged.
            const __m256i words = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 2));
            unsigned active = 255u ^ (unsigned) _mm256_movemask_ps(
                _mm256_castsi256_ps(_mm256_cmpeq_epi32(words, _mm256_setzero_si256())));
            while (active) {
                const int g = std::countr_zero(active);
                active &= active - 1;
                const uint32_t u = load32(b + 2 + 4 * g);
                signs |= u;
                // Missing halves may reread the other half, since their input is zero.
                const unsigned off0 = k * 1024u + (unsigned((u & 65535u) == 0) << 9);
                const unsigned off1 = k * 1024u + (unsigned((u >> 16) != 0) << 9);
                p.terms[a][g][used[g]] = {off0 | (off1 << 16), u, adjust};
                ++used[g];
            }
        }
        std::memcpy(p.used[a], used, sizeof used);
    }
    p.valid = !(signs & 0x80808080u);
}

// Each pair of code lines covers both 32-row halves of the tile. A worker
// owning the full tile can share the loads and the plan walk across halves.
template<int Halves>
struct Sums {
    __m512 lo[Halves], hi[Halves];
    void add(const Sums& other) {
        for (int h = 0; h < Halves; ++h) {
            lo[h] = _mm512_add_ps(lo[h], other.lo[h]);
            hi[h] = _mm512_add_ps(hi[h], other.hi[h]);
        }
    }
};

template<int Halves>
inline Sums<Halves> product(const uint8_t* lane, const Entry* list, int n, int g, int half, __m512i order) {
    const auto lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12));
    const auto nibble = _mm512_set1_epi8(15);
    const auto zero = _mm512_setzero_si512();
    const uint8_t* weights = lane + 4096 + 64 * g;
    Sums<Halves> sum{};
    for (int i = 0; i < n; ++i) {
        const unsigned pos = list[i].index;
        // The plan points at a live half even for an empty low pair.
        // The odd and even code-lines may be half a KiB apart. Prefetch both only
        // if the exact activation plan requests both. The scale line is shared by
        // all eight walks and is independent of which code half is present.
        if (i + 10 < n) {
            const unsigned look = list[i + 10].index;
            const unsigned low = look & 65535u, high = look >> 16;
            _mm_prefetch(reinterpret_cast<const char*>(weights + low), _MM_HINT_T0);
            if (low != high)
                _mm_prefetch(reinterpret_cast<const char*>(weights + high), _MM_HINT_T0);
            if (!g) _mm_prefetch(reinterpret_cast<const char*>(lane + ((look >> 4) & 4032)), _MM_HINT_T0);
        }
        const auto low = _mm512_load_si512(weights + (pos & 65535u));
        const auto high = _mm512_load_si512(weights + (pos >> 16));
        const auto u = _mm512_set1_epi32((int) list[i].input);
        const auto adj = _mm512_set1_epi32((int) list[i].adjust);
        const auto* s = reinterpret_cast<const __m128i*>(lane + ((pos >> 4) & 4032) + 32 * half);
        for (int h = 0; h < Halves; ++h) {
            const auto idx = _mm512_add_epi16(order, _mm512_set1_epi16(short(16 * h)));
            const auto w = _mm512_permutex2var_epi16(low, idx, high);
            const auto e0 = _mm512_cvtepu8_epi32(_mm_load_si128(s + 2 * h));
            const auto e1 = _mm512_cvtepu8_epi32(_mm_load_si128(s + 2 * h + 1));
            const auto d0 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(e0, 23), adj));
            const auto d1 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(e1, 23), adj));
            const auto l = _mm512_shuffle_epi8(lut, _mm512_and_si512(w, nibble));
            const auto hi = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(w, 4), nibble));
            const auto dot0 = _mm512_dpbusd_epi32(zero, u, l);
            const auto dot1 = _mm512_dpbusd_epi32(zero, u, hi);
            sum.lo[h] = _mm512_fmadd_ps(d0, _mm512_cvtepi32_ps(dot0), sum.lo[h]);
            sum.hi[h] = _mm512_fmadd_ps(d1, _mm512_cvtepi32_ps(dot1), sum.hi[h]);
        }
    }
    return sum;
}

template<int Halves>
inline void apply_tile(const uint8_t* tile, const Plan& p, float* dst, int r, int lo, int hi) {
    const int half = Halves == 2 ? 0 : (r >> 5) & 1;
    // Pair 16-bit halves for each output into a 4-byte VNNI lane.
    const auto order = _mm512_add_epi16(_mm512_set1_epi16(short(half * 16)),
        _mm512_setr_epi32(0x200000, 0x220002, 0x240004, 0x260006, 0x280008, 0x2a000a, 0x2c000c, 0x2e000e,
                          0x210001, 0x230003, 0x250005, 0x270007, 0x290009, 0x2b000b, 0x2d000d, 0x2f000f));
    // The rolling hints in product begin at term ten. Cover the cold prefix of
    // the next walk while the preceding one is still consuming its own terms.
    // Use only entries published by prepare. A zero half aliases the live half.
    auto prime = [&](int a, int g) {
        const uint8_t* lane = tile + a * kParity;
        const uint8_t* weights = lane + 4096 + 64 * g;
        const int stop = std::min(p.used[a][g], 10);
        for (int i = 0; i < stop; ++i) {
            const unsigned look = p.terms[a][g][i].index;
            const unsigned low = look & 65535u, high = look >> 16;
            _mm_prefetch(reinterpret_cast<const char*>(weights + low), _MM_HINT_T0);
            if (low != high)
                _mm_prefetch(reinterpret_cast<const char*>(weights + high), _MM_HINT_T0);
            if (!g) _mm_prefetch(reinterpret_cast<const char*>(lane + ((look >> 4) & 4032)), _MM_HINT_T0);
        }
    };
    Sums<Halves> sums[8];
    prime(0, 0);
    for (int g = 0; g < 8; ++g) {
        prime(1, g);
        sums[g] = product<Halves>(tile, p.terms[0][g], p.used[0][g], g, half, order);
        if (g + 1 < 8) prime(0, g + 1);
        sums[g].add(product<Halves>(tile + kParity, p.terms[1][g], p.used[1][g], g, half, order));
    }
    for (int d = 4; d; d >>= 1)
        for (int i = 0; i < d; ++i) sums[i].add(sums[i + d]);
    for (int h = 0; h < Halves; ++h) {
        const int row = r + h * 32;
        if (Halves == 2 || (row >= lo && row + 32 <= hi)) {
            _mm512_storeu_ps(dst + row, sums[0].lo[h]);
            _mm512_storeu_ps(dst + row + 16, sums[0].hi[h]);
        } else {
            alignas(64) float block[32];
            _mm512_store_ps(block, sums[0].lo[h]);
            _mm512_store_ps(block + 16, sums[0].hi[h]);
            const int start = std::max(lo, row), end = std::min(hi, row + 32);
            std::memcpy(dst + start, block + (start - row), (end - start) * sizeof(float));
        }
    }
}

void apply(const uint8_t* plane, const Plan& p, float* dst, int lo, int hi) {
    for (int r = lo & ~31; r < hi;) {
        const uint8_t* tile = plane + (r >> 6) * kTile;
        if ((r & 32) == 0 && r >= lo && r + 64 <= hi) {
            apply_tile<2>(tile, p, dst, r, lo, hi);
            r += 64;
        } else {
            apply_tile<1>(tile, p, dst, r, lo, hi);
            r += 32;
        }
    }
}
} // namespace basalt::kernels::cpu::sectors
