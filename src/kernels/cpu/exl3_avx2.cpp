// src/kernels/cpu/exl3_avx2.cpp - the EXL3 rows on AVX2 + FMA + F16C.  See exl3_cpu.hpp for the format and the
// arithmetic; this file computes the same integers and the same float chain as the scalar kernel.
// Compiled for AVX2 only and reached behind cpu_avx2_ok(), so nothing here can fault on an older CPU.
//
// Per block of 128 inputs (8 tiles) and group of 32 steps, a tile's 16 inputs against outputs g and g + 8.
// Eight states come from a 16-byte read of the tile in place, broadcast to both lanes, with a vpshufb, a
// variable shift and a mask; one read serves a whole group at K <= 3 and a chunk at K <= 6 (Tables::share),
// and group 0 reads the tile's last word stitched to its first bytes.  The byte sum of state * 0x83DCD12D is a
// vpmaddubsw and a vpmaddwd against ones; four state vectors pack to the 32 int16 weights in the activation's
// slot order, as two registers: the low 128-bit lane of each belongs to output g, the high lane to
// output g + 8.  One token skips the vpmaddwd against ones and the pack: the vpmaddubsw pairs meet the
// activation with each value doubled.  The - 510 of the weight comes off the block's sums once, as 510 times
// its activation sum.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"

#include <cmath>
#include <cstdlib>
#include <immintrin.h>

namespace basalt::kernels::cpu::exl3_detail {
namespace {

struct Chunk {
    // The 16 states of steps 16 c .. 16 c + 15, per half h of the chunk (steps 16 c + 8 h .. + 7), from
    // the tile in place: one 16-byte read at tile byte boff[h] (-1: the tile's last word, then its bytes 0 .. 11; only
    // chunks 0 and 1 have it) goes to both 128-bit lanes, bctl[h] (vpshufb) puts each state's three stream bytes in its
    // dword, and the dword is shifted right by bshr[h] and masked to 16 bits.  Every read lies inside the tile.  Halves
    // that share a window (Tables::share) have the same boff.
    alignas(32) uint8_t bctl[2][32];
    alignas(32) uint32_t bshr[2][8];
    int boff[2];
};
struct Tables {
    Chunk c[16];
    // Half chunks per window: 4 (a group's 32 steps in one read, K <= 3), 2 (a chunk, K <= 6) or 1.
    int share;
};

Tables make_tables(int k2) {
    Tables t{};
    // the byte-granular form, read from the tile in place.  Stream byte j (negative: the tile's last word,
    // which a tail-biting stream wraps to) is at 4 (floor(j / 4) + 1) + 3 - j mod 4 of [last word | words], i.e.
    // tile byte 4 floor(j / 4) + 3 - j mod 4.  State t: the three stream bytes from floor((e - 16) / 8) as a
    // big-endian 24-bit V, state = (V >> (8 - (e - 16) mod 8)) & 0xffff.
    const int bytes = 16 * k2;   // a tile
    int pos[32][8][3], lo[32], hi[32];   // per half chunk (2 c + h)
    for (int u = 0; u < 32; ++u) {
        lo[u] = 1 << 30;
        hi[u] = -1;
        for (int m = 0; m < 8; ++m) {
            const int e = exl3_step_end(k2, 8 * u + m), s0 = e - 16;
            const int sb = s0 >= 0 ? s0 / 8 : -((-s0 + 7) / 8), off = s0 - 8 * sb;
            for (int j = 0; j < 3; ++j) {   // dword byte j holds stream byte sb + 2 - j; byte 0 is unused at off 0
                const int sj = sb + 2 - j, fl = sj >= 0 ? sj / 4 : -((-sj + 3) / 4);
                const int p = (j == 0 && off == 0) ? -1 : 4 * (fl + 1) + 3 - (sj - 4 * fl);   // in [last word | words]
                pos[u][m][j] = p;
                if (p >= 0) {
                    lo[u] = p < lo[u] ? p : lo[u];
                    hi[u] = p > hi[u] ? p : hi[u];
                }
            }
            t.c[u / 2].bshr[u % 2][m] = (uint32_t) (8 - off);
        }
    }
    // One 16-byte window per `share` consecutive half chunks (4: a group, 2: a chunk, 1: a half), the widest that
    // every unit fits.  A window that reaches the last word reads [last word | tile bytes 0 .. 11] (boff -1, only in
    // the first window: chunks 0 and 1 at share 4); the others read 16 tile bytes, moved back from the tile's end, so no
    // read leaves the tile.
    const auto place = [&](int u0, int n, bool set) {
        int l = 1 << 30, h = -1;
        for (int u = u0; u < u0 + n; ++u) {
            l = lo[u] < l ? lo[u] : l;
            h = hi[u] > h ? hi[u] : h;
        }
        const int boff = l < 4 ? -1 : (l - 4 + 16 <= bytes ? l - 4 : bytes - 16), at = boff < 0 ? 0 : boff + 4;
        if ((l < 4 && u0 != 0) || l < at || h - at > 15) return false;
        for (int u = u0; set && u < u0 + n; ++u) {
            Chunk& ch = t.c[u / 2];
            ch.boff[u % 2] = boff;
            for (int m = 0; m < 8; ++m)
                for (int j = 0; j < 4; ++j)
                    ch.bctl[u % 2][4 * m + j] = (uint8_t) (j < 3 && pos[u][m][j] >= 0 ? pos[u][m][j] - at : 0x80);
        }
        return true;
    };
    t.share = 4;
    for (;; t.share /= 2) {
        bool ok = true;
        for (int u = 0; u < 32; u += t.share) ok = ok && place(u, t.share, false);
        if (ok) break;
        if (t.share == 1) {   // 8 steps of at most 8 bits and a 16-byte window always fit
            basalt::log::error("basalt", "exl3 tables: no window fits k2 %d", k2);
            std::abort();
        }
    }
    for (int u = 0; u < 32; u += t.share) place(u, t.share, true);
    return t;
}

// built on first use, which is behind cpu_avx2_ok
const Tables& tables(int k2) {
    struct All {
        Tables t[17];
        All() {
            for (int k = 2; k <= 16; ++k)
                if (exl3_supported(kExl3TypeBase + k)) t[k] = make_tables(k);
        }
    };
    static const All all;
    return all.t[k2];
}

// states 8 h .. 8 h + 7 of a 16-step chunk from the 16 bytes v (both lanes): a vpshufb that puts each state's three
// stream bytes in its dword, a variable shift and the 16-bit mask
inline __m256i states8(__m256i v, const Chunk& c, int h) {
    const __m256i s = _mm256_shuffle_epi8(v, _mm256_load_si256((const __m256i*) c.bctl[h]));
    return _mm256_and_si256(_mm256_srlv_epi32(s, _mm256_load_si256((const __m256i*) c.bshr[h])), _mm256_set1_epi32(0xffff));
}
inline __m256i bcast16(const uint8_t* p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) p)); }
// the 16 bytes of half h of chunk c: from the tile in place, or (boff -1) the stitched [last word | bytes 0 .. 11]
inline __m256i window(const uint8_t* tile, __m256i first, const Chunk& c, int h) {
    return c.boff[h] < 0 ? first : bcast16(tile + c.boff[h]);
}
// The four states8 vectors of group (lo, hi) of tile tp, (lo, 0) (hi, 0) (lo, 1) (hi, 1), from SH half chunks per
// window (Tables::share); g0: group 0, whose windows may wrap to the tile's last word.
template<int SH>
inline void states32(const uint8_t* tp, size_t tile, bool g0, const Chunk& lo, const Chunk& hi, __m256i (&st)[4]) {
    __m256i first = _mm256_setzero_si256();
    if (g0) {
        const __m128i last = _mm_loadu_si128((const __m128i*) (tp + tile - 16));
        first = _mm256_broadcastsi128_si256(_mm_alignr_epi8(_mm_loadu_si128((const __m128i*) tp), last, 12));
    }
    const auto win = [&](const Chunk& c, int h) { return g0 ? window(tp, first, c, h) : bcast16(tp + c.boff[h]); };
    __m256i v[4];
    if constexpr (SH == 4) {
        v[0] = v[1] = v[2] = v[3] = win(lo, 0);
    } else if constexpr (SH == 2) {
        v[0] = v[2] = win(lo, 0);
        v[1] = v[3] = win(hi, 0);
    } else {
        v[0] = win(lo, 0);
        v[1] = win(hi, 0);
        v[2] = win(lo, 1);
        v[3] = win(hi, 1);
    }
    st[0] = states8(v[0], lo, 0);
    st[1] = states8(v[1], hi, 0);
    st[2] = states8(v[2], lo, 1);
    st[3] = states8(v[3], hi, 1);
}

// bytesum(state * mul1) of 8 states, as int32 (the - 510 of the weight is taken from the block's sums once)
inline __m256i weights8(__m256i st) {
    const __m256i x = _mm256_mullo_epi32(st, _mm256_set1_epi32((int) kExl3Mul1));
    const __m256i s16 = _mm256_maddubs_epi16(x, _mm256_set1_epi8(1));
    return _mm256_madd_epi16(s16, _mm256_set1_epi16(1));
}

// hadamard128's butterflies on one block of 128 floats in sixteen registers: the same additions and
// subtractions in the same order, then the same scale
inline void fwht128(__m256 r[16]) {
    for (int i = 0; i < 16; ++i) {
        __m256 v = r[i], b;
        b = _mm256_permute_ps(v, 0xB1);
        v = _mm256_blend_ps(_mm256_add_ps(v, b), _mm256_sub_ps(b, v), 0xAA);
        b = _mm256_permute_ps(v, 0x4E);
        v = _mm256_blend_ps(_mm256_add_ps(v, b), _mm256_sub_ps(b, v), 0xCC);
        b = _mm256_permute2f128_ps(v, v, 1);
        r[i] = _mm256_blend_ps(_mm256_add_ps(v, b), _mm256_sub_ps(b, v), 0xF0);
    }
    for (int len = 1; len < 16; len <<= 1)
        for (int i = 0; i < 16; i += len << 1)
            for (int j = i; j < i + len; ++j) {
                const __m256 a = r[j], c = r[j + len];
                r[j] = _mm256_add_ps(a, c);
                r[j + len] = _mm256_sub_ps(a, c);
            }
    const __m256 scale = _mm256_set1_ps(1.0f / std::sqrt((float) kExl3Had));
    for (int i = 0; i < 16; ++i) r[i] = _mm256_mul_ps(r[i], scale);
}

inline __m256 f16x8(const uint8_t* p) { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) p)); }

inline float max8(__m256 m) {
    __m128 v = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_max_ss(v, _mm_shuffle_ps(v, v, 1)));
}

inline int32_t sum4(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1)));
}

// The 16 sums of a block from its eight groups' accumulators: the low 128-bit lane of acc[g] is output g's, the
// high lane output g + 8's.  Integer adds, so any order gives the same sums.
inline void reduce8(const __m256i (&acc)[8], __m256i& lo, __m256i& hi) {
    __m256i q[2];
    for (int h = 0; h < 2; ++h) {
        const __m256i* x = acc + 4 * h;
        const __m256i b01 = _mm256_add_epi32(_mm256_unpacklo_epi32(x[0], x[1]), _mm256_unpackhi_epi32(x[0], x[1]));
        const __m256i b23 = _mm256_add_epi32(_mm256_unpacklo_epi32(x[2], x[3]), _mm256_unpackhi_epi32(x[2], x[3]));
        // lane j: groups 4 h .. 4 h + 3 summed over lane j
        q[h] = _mm256_add_epi32(_mm256_unpacklo_epi64(b01, b23), _mm256_unpackhi_epi64(b01, b23));
    }
    lo = _mm256_permute2x128_si256(q[0], q[1], 0x20);   // outputs 0 .. 7
    hi = _mm256_permute2x128_si256(q[0], q[1], 0x31);   // outputs 8 .. 15
}

}  // namespace

void prep_avx2(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a) {
    // A tile's 16 int16 after the pack below are the input pairs (2 p, 2 p + 1) in the order 0 1 4 5 2 3 6 7; a
    // slot pair of qp holds one input pair, so each half of qp is a permutation of those eight 32-bit lanes.
    constexpr int kPackedAt[8] = {0, 1, 4, 5, 2, 3, 6, 7};
    alignas(32) int32_t idx[2][8];
    for (int j = 0; j < 16; ++j) idx[j / 8][j % 8] = kPackedAt[kExl3Slot[2 * j] / 2];
    const __m256i ix0 = _mm256_load_si256((const __m256i*) idx[0]), ix1 = _mm256_load_si256((const __m256i*) idx[1]);
    const __m256 sign = _mm256_set1_ps(-0.0f);
    float sum = 0.0f;
    for (int b = 0; b < n / kExl3Had; ++b) {
        __m256 r[16];
        for (int i = 0; i < 16; ++i)
            r[i] = _mm256_mul_ps(_mm256_loadu_ps(x + b * kExl3Had + 8 * i), f16x8(suh_f16 + 2 * (b * kExl3Had + 8 * i)));
        fwht128(r);
        __m256 m = _mm256_andnot_ps(sign, r[0]);
        for (int i = 1; i < 16; ++i) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, r[i]));
        const float amax = max8(m);
        const bool live = amax >= kExl3MinAmax;   // the scalar rule
        const __m256 inv = _mm256_set1_ps(live ? 32767.0f / amax : 0.0f);
        a.d[b] = live ? amax / 32767.0f : 0.0f;
        __m256i qs = _mm256_setzero_si256();
        for (int kt = 0; kt < 8; ++kt) {
            const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(r[2 * kt], inv));
            const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(r[2 * kt + 1], inv));
            qs = _mm256_add_epi32(qs, _mm256_add_epi32(q0, q1));
            const __m256i q16 = _mm256_packs_epi32(q0, q1);
            int16_t* qp = a.qp[8 * b + kt];
            _mm256_store_si256((__m256i*) qp, _mm256_permutevar8x32_epi32(q16, ix0));
            _mm256_store_si256((__m256i*) (qp + 16), _mm256_permutevar8x32_epi32(q16, ix1));
        }
        const int32_t qsum = sum4(_mm_add_epi32(_mm256_castsi256_si128(qs), _mm256_extracti128_si256(qs, 1)));
        a.qs[b] = qsum;
        sum = std::fma((float) qsum, a.d[b], sum);
    }
    a.off = sum * kExl3Offset;
}

void finish_avx2(float* v, const uint8_t* svh_f16, int r0, int r1) {
    for (int b = r0; b < r1; b += kExl3Had) {
        __m256 r[16];
        for (int i = 0; i < 16; ++i) r[i] = _mm256_loadu_ps(v + b + 8 * i);
        fwht128(r);
        for (int i = 0; i < 16; ++i) _mm256_storeu_ps(v + b + 8 * i, _mm256_mul_ps(r[i], f16x8(svh_f16 + 2 * (b + 8 * i))));
    }
}

namespace {

template<int NT, int SH>
void rows_nt(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1) {
    const Tables& tb = tables(k2);
    const int kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * kt_n * tile;
        __m256 facc[NT][2];
        for (int t = 0; t < NT; ++t) facc[t][0] = facc[t][1] = _mm256_setzero_ps();
        for (int b = 0; b < kt_n / 8; ++b) {
            const uint8_t* bp = wb + (size_t) 8 * b * tile;
            __m256i blk[NT][8];
            for (int g = 0; g < 8; ++g) {
                const Chunk& lo = tb.c[2 * g];
                const Chunk& hi = tb.c[2 * g + 1];
                __m256i acc[NT];
                for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_si256();
                for (int i = 0; i < 8; ++i) {
                    __m256i st[4];
                    states32<SH>(bp + (size_t) i * tile, tile, g == 0, lo, hi, st);
                    const __m256i w0 = _mm256_packs_epi32(weights8(st[0]), weights8(st[1]));
                    const __m256i w1 = _mm256_packs_epi32(weights8(st[2]), weights8(st[3]));
                    for (int t = 0; t < NT; ++t) {
                        const int16_t* qp = a[t]->qp[8 * b + i];
                        const __m256i p0 = _mm256_madd_epi16(w0, _mm256_load_si256((const __m256i*) qp));
                        const __m256i p1 = _mm256_madd_epi16(w1, _mm256_load_si256((const __m256i*) (qp + 16)));
                        acc[t] = _mm256_add_epi32(acc[t], _mm256_add_epi32(p0, p1));
                    }
                }
                for (int t = 0; t < NT; ++t) blk[t][g] = acc[t];
            }
            for (int t = 0; t < NT; ++t) {
                // the sums hold sum S q with the int32 wrap (S up to 1020); the weight's - 510 is 510 sum q, and the
                // exact sum of (S - 510) q fits in int32, so the wrapped difference is exact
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

// One token: the byte-pair sums of 8 states go to vpmaddwd against the activation with each value in both words of
// its dword, so S q per dword without the vpmaddwd against ones and the pack.  The same integers in the same lanes as
// rows_nt, so the same sums.
template<int SH>
void rows_nt1(int k2, const uint8_t* w, int n_in, const Exl3Act* a, float* out, int r0, int r1) {
    const Tables& tb = tables(k2);
    const int kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    const __m256i ones8 = _mm256_set1_epi8(1);
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * kt_n * tile;
        __m256 facc0 = _mm256_setzero_ps(), facc1 = _mm256_setzero_ps();
        for (int b = 0; b < kt_n / 8; ++b) {
            const uint8_t* bp = wb + (size_t) 8 * b * tile;
            // per tile, the activation for states8(lo, 0), (hi, 0), (lo, 1), (hi, 1): qp's halves, each word doubled
            __m256i qd[8][4];
            for (int i = 0; i < 8; ++i) {
                const __m256i q0 = _mm256_load_si256((const __m256i*) a->qp[8 * b + i]);
                const __m256i q1 = _mm256_load_si256((const __m256i*) (a->qp[8 * b + i] + 16));
                qd[i][0] = _mm256_unpacklo_epi16(q0, q0);
                qd[i][1] = _mm256_unpackhi_epi16(q0, q0);
                qd[i][2] = _mm256_unpacklo_epi16(q1, q1);
                qd[i][3] = _mm256_unpackhi_epi16(q1, q1);
            }
            const auto dot = [&](__m256i st, __m256i q) {
                const __m256i x = _mm256_mullo_epi32(st, _mm256_set1_epi32((int) kExl3Mul1));
                return _mm256_madd_epi16(_mm256_maddubs_epi16(x, ones8), q);
            };
            __m256i blk[8];
            for (int g = 0; g < 8; ++g) {
                const Chunk& lo = tb.c[2 * g];
                const Chunk& hi = tb.c[2 * g + 1];
                __m256i acc = _mm256_setzero_si256();
                for (int i = 0; i < 8; ++i) {
                    __m256i st[4];
                    states32<SH>(bp + (size_t) i * tile, tile, g == 0, lo, hi, st);
                    const __m256i p0 = _mm256_add_epi32(dot(st[0], qd[i][0]), dot(st[1], qd[i][1]));
                    const __m256i p1 = _mm256_add_epi32(dot(st[2], qd[i][2]), dot(st[3], qd[i][3]));
                    acc = _mm256_add_epi32(acc, _mm256_add_epi32(p0, p1));
                }
                blk[g] = acc;
            }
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
void rows_sh(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: rows_nt1<SH>(k2, w, n_in, a[0], out[0], r0, r1); break;
        case 2: rows_nt<2, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 3: rows_nt<3, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 4: rows_nt<4, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 5: rows_nt<5, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 6: rows_nt<6, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 7: rows_nt<7, SH>(k2, w, n_in, a, out, r0, r1); break;
        default: rows_nt<8, SH>(k2, w, n_in, a, out, r0, r1); break;
    }
}

}  // namespace

void rows_avx2(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    const int sh = tables(k2).share;
    if (sh == 4) rows_sh<4>(k2, w, n_in, a, nt, out, r0, r1);
    else if (sh == 2) rows_sh<2>(k2, w, n_in, a, nt, out, r0, r1);
    else rows_sh<1>(k2, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
