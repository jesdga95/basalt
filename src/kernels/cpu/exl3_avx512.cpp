#include <type_traits>
// src/kernels/cpu/exl3_avx512.cpp - the EXL3 rows on AVX-512 (F + BW + VL + DQ).  See exl3_cpu.hpp for the format
// and exl3_avx2.cpp for the table math; this widens the trellis state decode and dot product to 512 bits (16 states
// per register instead of 8), computing the exact same integers and float chain as the AVX2 and scalar kernels.
// Compiled for AVX-512 only and reached behind cpu_avx512_ok(), so nothing here can fault on an older CPU.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"

#include <cstdlib>
#include <immintrin.h>

namespace basalt::kernels::cpu::exl3_detail {
namespace {

struct Chunk512 {
    // Both halves of a 16-step chunk packed into 64-byte AVX-512 vectors: low 256 bits = half 0, high 256 bits = half 1.
    alignas(64) uint8_t bctl[64];
    alignas(64) uint32_t bshr[16];
    int boff[2];
};

struct Tables512 {
    Chunk512 c[16];
    int share;
};

Tables512 make_tables512(int k2) {
    Tables512 t{};
    const int bytes = 16 * k2;
    int pos[32][8][3], lo[32], hi[32];
    for (int u = 0; u < 32; ++u) {
        lo[u] = 1 << 30;
        hi[u] = -1;
        for (int m = 0; m < 8; ++m) {
            const int e = exl3_step_end(k2, 8 * u + m), s0 = e - 16;
            const int sb = s0 >= 0 ? s0 / 8 : -((-s0 + 7) / 8), off = s0 - 8 * sb;
            for (int j = 0; j < 3; ++j) {
                const int sj = sb + 2 - j, fl = sj >= 0 ? sj / 4 : -((-sj + 3) / 4);
                const int p = (j == 0 && off == 0) ? -1 : 4 * (fl + 1) + 3 - (sj - 4 * fl);
                pos[u][m][j] = p;
                if (p >= 0) {
                    lo[u] = p < lo[u] ? p : lo[u];
                    hi[u] = p > hi[u] ? p : hi[u];
                }
            }
            t.c[u / 2].bshr[(u % 2) * 8 + m] = (uint32_t) (8 - off);
        }
    }
    const auto place = [&](int u0, int n, bool set) {
        int l = 1 << 30, h = -1;
        for (int u = u0; u < u0 + n; ++u) {
            l = lo[u] < l ? lo[u] : l;
            h = hi[u] > h ? hi[u] : h;
        }
        const int boff = l < 4 ? -1 : (l - 4 + 16 <= bytes ? l - 4 : bytes - 16), at = boff < 0 ? 0 : boff + 4;
        if ((l < 4 && u0 != 0) || l < at || h - at > 15) return false;
        for (int u = u0; set && u < u0 + n; ++u) {
            Chunk512& ch = t.c[u / 2];
            ch.boff[u % 2] = boff;
            const int base = (u % 2) * 32;
            for (int m = 0; m < 8; ++m)
                for (int j = 0; j < 4; ++j)
                    ch.bctl[base + 4 * m + j] = (uint8_t) (j < 3 && pos[u][m][j] >= 0 ? pos[u][m][j] - at : 0x80);
        }
        return true;
    };
    t.share = 4;
    for (;; t.share /= 2) {
        bool ok = true;
        for (int u = 0; u < 32; u += t.share) ok = ok && place(u, t.share, false);
        if (ok) break;
        if (t.share == 1) {
            basalt::log::error("basalt", "exl3 avx512 tables: no window fits k2 %d", k2);
            std::abort();
        }
    }
    for (int u = 0; u < 32; u += t.share) place(u, t.share, true);
    return t;
}

const Tables512& tables512(int k2) {
    struct All {
        Tables512 t[17];
        All() {
            for (int k = 2; k <= 16; ++k)
                if (exl3_supported(kExl3TypeBase + k)) t[k] = make_tables512(k);
        }
    };
    static const All all;
    return all.t[k2];
}

// 16 states (both halves of a chunk) from 512-bit window v
inline __m512i states16(__m512i v, const Chunk512& c) {
    const __m512i s = _mm512_shuffle_epi8(v, _mm512_load_si512((const __m512i*) c.bctl));
    return _mm512_and_si512(_mm512_srlv_epi32(s, _mm512_load_si512((const __m512i*) c.bshr)), _mm512_set1_epi32(0xffff));
}

inline __m512i bcast16_512(const uint8_t* p) { return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) p)); }
inline __m256i bcast16_256(const uint8_t* p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) p)); }

template<bool First>
inline __m512i window_pair(const uint8_t* tile, __m128i first128, const Chunk512& c) {
    const __m128i w0 = (First && c.boff[0] < 0) ? first128 : _mm_loadu_si128((const __m128i*) (tile + c.boff[0]));
    const __m128i w1 = (First && c.boff[1] < 0) ? first128 : _mm_loadu_si128((const __m128i*) (tile + c.boff[1]));
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_broadcastsi128_si256(w0)), _mm256_broadcastsi128_si256(w1), 1);
}

// 32 states of group (lo, hi) in two 512-bit vectors: st0 = [(lo,0)|(lo,1)], st1 = [(hi,0)|(hi,1)].
template<int SH, bool First>
inline void states32_512(const uint8_t* tp, size_t tile, const Chunk512& lo, const Chunk512& hi,
                         __m512i& st0, __m512i& st1) {
    __m128i first128 = _mm_setzero_si128();
    if constexpr (First) {
        const __m128i last = _mm_loadu_si128((const __m128i*) (tp + tile - 16));
        first128 = _mm_alignr_epi8(_mm_loadu_si128((const __m128i*) tp), last, 12);
    }
    __m512i v0, v1;
    if constexpr (SH == 4) {
        v0 = v1 = (First && lo.boff[0] < 0) ? _mm512_broadcast_i32x4(first128) : bcast16_512(tp + lo.boff[0]);
    } else if constexpr (SH == 2) {
        v0 = (First && lo.boff[0] < 0) ? _mm512_broadcast_i32x4(first128) : bcast16_512(tp + lo.boff[0]);
        v1 = (First && hi.boff[0] < 0) ? _mm512_broadcast_i32x4(first128) : bcast16_512(tp + hi.boff[0]);
    } else {
        v0 = window_pair<First>(tp, first128, lo);
        v1 = window_pair<First>(tp, first128, hi);
    }
    st0 = states16(v0, lo);
    st1 = states16(v1, hi);
}

inline __m512i weights16(__m512i st) {
    const __m512i x = _mm512_mullo_epi32(st, _mm512_set1_epi32((int) kExl3Mul1));
    const __m512i s16 = _mm512_maddubs_epi16(x, _mm512_set1_epi8(1));
    return _mm512_madd_epi16(s16, _mm512_set1_epi16(1));
}

inline __m256i fold512(__m512i v) {
    return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
}

inline void reduce8(const __m256i (&acc)[8], __m256i& lo, __m256i& hi) {
    __m256i q[2];
    for (int h = 0; h < 2; ++h) {
        const __m256i* x = acc + 4 * h;
        const __m256i b01 = _mm256_add_epi32(_mm256_unpacklo_epi32(x[0], x[1]), _mm256_unpackhi_epi32(x[0], x[1]));
        const __m256i b23 = _mm256_add_epi32(_mm256_unpacklo_epi32(x[2], x[3]), _mm256_unpackhi_epi32(x[2], x[3]));
        q[h] = _mm256_add_epi32(_mm256_unpacklo_epi64(b01, b23), _mm256_unpackhi_epi64(b01, b23));
    }
    lo = _mm256_permute2x128_si256(q[0], q[1], 0x20);
    hi = _mm256_permute2x128_si256(q[0], q[1], 0x31);
}

template<int NT, int SH>
void rows_nt_512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1) {
    const Tables512& tb = tables512(k2);
    const int kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * kt_n * tile;
        __m256 facc[NT][2];
        for (int t = 0; t < NT; ++t) facc[t][0] = facc[t][1] = _mm256_setzero_ps();
        for (int b = 0; b < kt_n / 8; ++b) {
            const uint8_t* bp = wb + (size_t) 8 * b * tile;
            __m256i blk[NT][8];
            const auto run_group = [&](int g, auto first) {
                const Chunk512& lo = tb.c[2 * g];
                const Chunk512& hi = tb.c[2 * g + 1];
                __m512i acc[NT];
                for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
                for (int i = 0; i < 8; ++i) {
                    __m512i st0, st1;
                    states32_512<SH, decltype(first)::value>(bp + (size_t) i * tile, tile, lo, hi, st0, st1);
                    const __m512i w01 = _mm512_packs_epi32(weights16(st0), weights16(st1));
                    for (int t = 0; t < NT; ++t) {
                        const __m512i q = _mm512_load_si512((const __m512i*) a[t]->qp[8 * b + i]);
                        acc[t] = _mm512_add_epi32(acc[t], _mm512_madd_epi16(w01, q));
                    }
                }
                for (int t = 0; t < NT; ++t) blk[t][g] = fold512(acc[t]);
            };
            run_group(0, std::true_type{});
            for (int g = 1; g < 8; ++g) run_group(g, std::false_type{});
            for (int t = 0; t < NT; ++t) {
                __m256i s0, s1;
                reduce8(blk[t], s0, s1);
                const __m256 d = _mm256_set1_ps(a[t]->d[b]);
                const __m256i c510 = _mm256_set1_epi32((int) ((uint32_t) a[t]->qs[b] * 510u));
                facc[t][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s0, c510)), d, facc[t][0]);
                facc[t][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s1, c510)), d, facc[t][1]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const __m256 kinv = _mm256_set1_ps(kExl3KInv), off = _mm256_set1_ps(a[t]->off);
            _mm256_storeu_ps(out[t] + 16 * band, _mm256_fmadd_ps(facc[t][0], kinv, off));
            _mm256_storeu_ps(out[t] + 16 * band + 8, _mm256_fmadd_ps(facc[t][1], kinv, off));
        }
    }
}

template<int SH>
void rows_nt1_512(int k2, const uint8_t* w, int n_in, const Exl3Act* a, float* out, int r0, int r1) {
    const Tables512& tb = tables512(k2);
    const int kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    const __m512i ones8 = _mm512_set1_epi8(1);
    const __m512i mul1 = _mm512_set1_epi32((int) kExl3Mul1);
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * kt_n * tile;
        __m256 facc0 = _mm256_setzero_ps(), facc1 = _mm256_setzero_ps();
        for (int b = 0; b < kt_n / 8; ++b) {
            const uint8_t* bp = wb + (size_t) 8 * b * tile;
            __m512i qd[8][2];
            for (int i = 0; i < 8; ++i) {
                const __m512i q = _mm512_load_si512((const __m512i*) a->qp[8 * b + i]);
                qd[i][0] = _mm512_unpacklo_epi16(q, q);
                qd[i][1] = _mm512_unpackhi_epi16(q, q);
            }
            const auto dot = [&](__m512i st, __m512i q) {
                const __m512i x = _mm512_mullo_epi32(st, mul1);
                return _mm512_madd_epi16(_mm512_maddubs_epi16(x, ones8), q);
            };
            __m256i blk[8];
            const auto run_group = [&](int g, auto first) {
                const Chunk512& lo = tb.c[2 * g];
                const Chunk512& hi = tb.c[2 * g + 1];
                __m512i acc = _mm512_setzero_si512();
                for (int i = 0; i < 8; ++i) {
                    __m512i st0, st1;
                    states32_512<SH, decltype(first)::value>(bp + (size_t) i * tile, tile, lo, hi, st0, st1);
                    acc = _mm512_add_epi32(acc, _mm512_add_epi32(dot(st0, qd[i][0]), dot(st1, qd[i][1])));
                }
                blk[g] = fold512(acc);
            };
            run_group(0, std::true_type{});
            for (int g = 1; g < 8; ++g) run_group(g, std::false_type{});
            __m256i s0, s1;
            reduce8(blk, s0, s1);
            const __m256 d = _mm256_set1_ps(a->d[b]);
            const __m256i c510 = _mm256_set1_epi32((int) ((uint32_t) a->qs[b] * 510u));
            facc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s0, c510)), d, facc0);
            facc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s1, c510)), d, facc1);
        }
        const __m256 kinv = _mm256_set1_ps(kExl3KInv), off = _mm256_set1_ps(a->off);
        _mm256_storeu_ps(out + 16 * band, _mm256_fmadd_ps(facc0, kinv, off));
        _mm256_storeu_ps(out + 16 * band + 8, _mm256_fmadd_ps(facc1, kinv, off));
    }
}

template<int SH>
void rows_sh_512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: rows_nt1_512<SH>(k2, w, n_in, a[0], out[0], r0, r1); break;
        case 2: rows_nt_512<2, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 3: rows_nt_512<3, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 4: rows_nt_512<4, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 5: rows_nt_512<5, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 6: rows_nt_512<6, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 7: rows_nt_512<7, SH>(k2, w, n_in, a, out, r0, r1); break;
        default: rows_nt_512<8, SH>(k2, w, n_in, a, out, r0, r1); break;
    }
}

}  // namespace

void rows_avx512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    const int sh = tables512(k2).share;
    if (sh == 4) rows_sh_512<4>(k2, w, n_in, a, nt, out, r0, r1);
    else if (sh == 2) rows_sh_512<2>(k2, w, n_in, a, nt, out, r0, r1);
    else rows_sh_512<1>(k2, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
