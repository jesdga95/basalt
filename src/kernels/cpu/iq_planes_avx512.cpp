// src/kernels/cpu/iq_planes_avx512.cpp - the bit-plane expert rows (iq_planes.hpp), AVX-512 with VNNI and no VBMI.
// The integer sums and the order of the float additions are the exact i-quant rows' (iq_avx512.cpp).
#include "basalt/kernels/cpu/iq_planes.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/compiler.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

#include "iq_avx512_rows.inc"

constexpr bool plane_type(int ty) { return ty == 19 || ty == 16 || ty == 17 || ty == 22; }
constexpr size_t iq_block(int ty) { return ty == 19 ? 50 : ty == 16 ? 66 : ty == 17 ? 74 : 82; }
// masks, scales, d
constexpr size_t plane_block(int ty) { return ty == 19 ? 64 + 8 + 2 : ty == 16 ? 96 + 4 + 2 : 96 + 8 + 2; }

struct Geometry {
    size_t gu_row, up_off, down_off, down_row, bytes;
};
Geometry geometry(const NativeFmt& f) {
    Geometry g{};
    g.gu_row = plane_block(f.gu_type) * (size_t) (f.n_embd / QK_K);
    g.up_off = g.gu_row * (size_t) f.n_ff;
    g.down_off = 2 * g.up_off;
    g.down_row = plane_block(f.d_type) * (size_t) (f.n_ffk / QK_K);
    g.bytes = (g.down_off + g.down_row * (size_t) f.n_embd + 4095) / 4096 * 4096;
    return g;
}

inline void put64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }

template <int TY>
void fill_row(const uint8_t* w, int nb, uint8_t* o) {
    for (int i = 0; i < nb; ++i, w += iq_block(TY), o += plane_block(TY)) {
        _mm_prefetch((const char*) w + prefetch_ahead, _MM_HINT_T0);
        if constexpr (TY == 19) {
            for (int j = 0; j < 4; ++j) {
                const uint8_t* qs = w + 2 + 8 * j;
                const uint16_t qh0 = u16(w + 34 + 4 * j), qh1 = u16(w + 34 + 4 * j + 2);
                const uint64_t i0 = _pdep_u64(u32(qs), 0x00ff00ff00ff00ffULL) | _pdep_u64(qh0, 0x0700070007000700ULL);
                const uint64_t i1 = _pdep_u64(u32(qs + 4), 0x00ff00ff00ff00ffULL) | _pdep_u64(qh1, 0x0700070007000700ULL);
                const __m512i g = _mm512_set_epi64((long long) iq1s_grid[i1 >> 48], (long long) iq1s_grid[(i1 >> 32) & 0xffff],
                                                   (long long) iq1s_grid[(i1 >> 16) & 0xffff], (long long) iq1s_grid[i1 & 0xffff],
                                                   (long long) iq1s_grid[i0 >> 48], (long long) iq1s_grid[(i0 >> 32) & 0xffff],
                                                   (long long) iq1s_grid[(i0 >> 16) & 0xffff], (long long) iq1s_grid[i0 & 0xffff]);
                put64(o + 16 * j, _cvtmask64_u64(_mm512_test_epi8_mask(g, g)));
                put64(o + 16 * j + 8, _cvtmask64_u64(_mm512_movepi8_mask(g)));
                // 2 * scale + 1 in the low bits, the sign of the shift term in the top bit
                o[64 + 2 * j] = (uint8_t) ((2 * ((qh0 >> 12) & 7) + 1) | (qh0 >> 15 << 7));
                o[65 + 2 * j] = (uint8_t) ((2 * ((qh1 >> 12) & 7) + 1) | (qh1 >> 15 << 7));
            }
            std::memcpy(o + 72, w, 2);
        } else {
            const __m512i v8 = _mm512_set1_epi8(8), v43 = _mm512_set1_epi8(43);
            for (int j = 0; j < 4; ++j) {
                __m512i g, sc;
                __mmask64 m;
                Fmt<TY>::decode(w, j, g, m, sc);
                put64(o + 24 * j, _cvtmask64_u64(_mm512_cmpgt_epi8_mask(g, v8)));
                put64(o + 24 * j + 8, _cvtmask64_u64(_mm512_cmpeq_epi8_mask(g, v43)));
                put64(o + 24 * j + 16, _cvtmask64_u64(m));
                if constexpr (TY == 16)   // the two 4-bit scales on top of the sign words
                    o[96 + j] = (uint8_t) ((u32(w + 2 + 16 * j + 4) >> 28) | (u32(w + 2 + 16 * j + 12) >> 28 << 4));
            }
            if constexpr (TY == 17) std::memcpy(o + 96, w + 66, 8);
            if constexpr (TY == 22) std::memcpy(o + 96, w + 74, 8);
            std::memcpy(o + plane_block(TY) - 2, w, 2);
        }
    }
}

inline float hsum8(__m256 x) {
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

// one row for NT tokens; IQ2_XS and IQ2_S planes are laid out alike
template <int TY, int NT>
inline void plane_dot(const uint8_t* row, int nb, const block_q8_K* const* y, float* res) {
    constexpr size_t B = plane_block(TY);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i v8 = _mm512_set1_epi8(8), v25 = _mm512_set1_epi8(25), v43 = _mm512_set1_epi8(43);
    const __m512i halves = _mm512_inserti64x4(zero, _mm256_set1_epi16(1), 1);
    const __m512i quarters = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0,
                                              0, 0, 0, 0, 0);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 accum[NT];
    float accum1[NT];
    for (int t = 0; t < NT; ++t) {
        accum[t] = _mm256_setzero_ps();
        accum1[t] = 0;
    }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = row + (size_t) i * B;
        _mm_prefetch((const char*) b + prefetch_ahead, _MM_HINT_T0);
        _mm_prefetch((const char*) b + prefetch_ahead + 64, _MM_HINT_T0);
        __m512i acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = zero;
        for (int j = 0; j < 4; ++j) {
            if constexpr (TY == 19) {
                const __mmask64 nz = _cvtu64_mask64(u64(b + 16 * j)), sg = _cvtu64_mask64(u64(b + 16 * j + 8));
                const uint32_t s0 = b[64 + 2 * j] & 15u, s1 = b[65 + 2 * j] & 15u;
                const __m512i ls = _mm512_permutexvar_epi16(halves, _mm512_set1_epi32((int) (s0 * 0x0101u | s1 * 0x01010000u)));
                const __m512i g = _mm512_maskz_mov_epi8(nz, ls);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    acc[t] = _mm512_dpbusd_epi32(acc[t], g, _mm512_mask_sub_epi8(yv, sg, zero, yv));
                }
            } else {
                const __mmask64 hi = _cvtu64_mask64(u64(b + 24 * j)), top = _cvtu64_mask64(u64(b + 24 * j + 8));
                const __mmask64 sg = _cvtu64_mask64(u64(b + 24 * j + 16));
                const __m512i g = _mm512_mask_mov_epi8(_mm512_mask_mov_epi8(v8, hi, v25), top, v43);
                __m512i sc;
                if constexpr (TY == 16) {
                    const uint32_t s = b[96 + j];
                    sc = _mm512_permutexvar_epi16(halves, _mm512_set1_epi32((int) ((2 * (s & 15) + 1) | (2 * (s >> 4) + 1) << 16)));
                } else {
                    const uint64_t s = _pdep_u64(u16(b + 96 + 2 * j), 0x000F000F000F000FULL);
                    sc = _mm512_permutexvar_epi16(quarters, _mm512_set1_epi64((long long) (2 * s + 0x0001000100010001ULL)));
                }
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    acc[t] = _mm512_dpwssd_epi32(acc[t], _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, sg, zero, yv)), sc);
                }
            }
        }
        const float dw = h2f(u16(b + B - 2));
        __m256i lss = _mm256_setzero_si256();
        if constexpr (TY == 19) {
            const __m256i s = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (b + 64)));
            const __m256i neg = _mm256_srai_epi32(_mm256_slli_epi32(s, 24), 31), v = _mm256_and_si256(s, _mm256_set1_epi32(15));
            lss = _mm256_sub_epi32(_mm256_xor_si256(v, neg), neg);
        }
        for (int t = 0; t < NT; ++t) {
            const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(acc[t]), _mm512_extracti64x4_epi64(acc[t], 1));
            const float d = y[t][i].d * dw;
            accum[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accum[t]);
            if constexpr (TY == 19) {
                const __m256i pairs = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*) y[t][i].bsums), ones);
                const __m256i s8 = _mm256_mullo_epi32(pairs, lss);
                __m128i t4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
                t4 = _mm_add_epi32(t4, _mm_unpackhi_epi64(t4, t4));
                const int sumi1 = _mm_cvtsi128_si32(_mm_add_epi32(t4, _mm_shuffle_epi32(t4, 1)));
                accum1[t] += d * sumi1;
            }
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = TY == 19 ? hsum8(accum[t]) + IQ1S_DELTA * accum1[t] : 0.125f * hsum8(accum[t]);
}

template <int TY>
inline void plane_dots(const uint8_t* row, int nb, const block_q8_K* const* y, int nt, float* res) {
    for (; nt > 0; nt -= 4, y += 4, res += 4)
        switch (nt) {
            case 1: plane_dot<TY, 1>(row, nb, y, res); return;
            case 2: plane_dot<TY, 2>(row, nb, y, res); return;
            case 3: plane_dot<TY, 3>(row, nb, y, res); return;
            default: plane_dot<TY, 4>(row, nb, y, res);
        }
}

template <int TY>
void gu_rows(const NativeFmt& f, const Geometry& g, const uint8_t* blob, uint8_t* planes, bool fill, const void* const* act,
             int nt, float* const* ff, int r0, int r1) {
    const block_q8_K* const* y = (const block_q8_K* const*) act;
    const int nb = (int) (f.n_embd / QK_K);
    const float limit = f.swiglu_limit;
    float gt[MAXT], u[MAXT];
    for (int r = r0; r < r1; ++r) {
        uint8_t* pg = planes + (size_t) r * g.gu_row;
        uint8_t* pu = pg + g.up_off;
        if (fill) {
            fill_row<TY>(blob + (size_t) r * f.gu_row, nb, pg);
            fill_row<TY>(blob + f.up_off + (size_t) r * f.gu_row, nb, pu);
        }
        plane_dots<TY>(pg, nb, y, nt, gt);
        plane_dots<TY>(pu, nb, y, nt, u);
        for (int t = 0; t < nt; ++t) {
            if (limit > 0.f) {
                gt[t] = std::fmin(gt[t], limit);
                u[t] = std::fmax(std::fmin(u[t], limit), -limit);
            }
            ff[t][r] = (gt[t] / (1.f + std::exp(-gt[t]))) * u[t];
        }
    }
}

template <int TY>
void down_rows(const NativeFmt& f, const Geometry& g, const uint8_t* blob, uint8_t* planes, bool fill, const void* const* hq,
               int nt, float* const* out, int r0, int r1) {
    const int nb = (int) (f.n_ffk / QK_K);
    float res[MAXT];
    for (int r = r0; r < r1; ++r) {
        uint8_t* p = planes + g.down_off + (size_t) r * g.down_row;
        if (fill) fill_row<TY>(blob + f.down_off + (size_t) r * f.d_row, nb, p);
        plane_dots<TY>(p, nb, (const block_q8_K* const*) hq, nt, res);
        for (int t = 0; t < nt; ++t) out[t][r] = res[t];
    }
}

}  // namespace

bool iq_planes_fits(const NativeFmt& f) {
    // a CPU with VBMI has its own, faster i-quant rows
    static const bool cpu = cpu_avx512_novbmi_ok() && cpu_bmi2_fast_ok() && !cpu_avx512_ok();
    return cpu && plane_type(f.gu_type) && plane_type(f.d_type) && f.up_type == f.gu_type && f.n_embd > 0 &&
           f.n_embd % QK_K == 0 && f.n_ffk > 0 && f.n_ffk % QK_K == 0 && f.tail == 0 && f.gate_softcap <= 0.f &&
           f.up_softcap <= 0.f && !f.gelu && f.relu2_cap <= 0.f && !f.down_sectors && !f.sparse_down;
}
size_t iq_planes_bytes(const NativeFmt& f) { return geometry(f).bytes; }
size_t iq_planes_down_row(const NativeFmt& f) { return geometry(f).down_row; }
size_t iq_planes_down_offset(const NativeFmt& f, int r) { return geometry(f).down_off + (size_t) r * geometry(f).down_row; }

void iq_planes_gu_rows(const NativeFmt& f, const uint8_t* blob, uint8_t* planes, bool fill, const void* const* act, int nt,
                       float* const* ff, int r0, int r1) {
    const Geometry g = geometry(f);
    switch (f.gu_type) {
        case 19: gu_rows<19>(f, g, blob, planes, fill, act, nt, ff, r0, r1); break;
        case 16: gu_rows<16>(f, g, blob, planes, fill, act, nt, ff, r0, r1); break;
        case 17: gu_rows<17>(f, g, blob, planes, fill, act, nt, ff, r0, r1); break;
        default: gu_rows<22>(f, g, blob, planes, fill, act, nt, ff, r0, r1); break;
    }
}

void iq_planes_down_rows(const NativeFmt& f, const uint8_t* blob, uint8_t* planes, bool fill, const void* const* hq, int nt,
                         float* const* out, int r0, int r1) {
    const Geometry g = geometry(f);
    switch (f.d_type) {
        case 19: down_rows<19>(f, g, blob, planes, fill, hq, nt, out, r0, r1); break;
        case 16: down_rows<16>(f, g, blob, planes, fill, hq, nt, out, r0, r1); break;
        case 17: down_rows<17>(f, g, blob, planes, fill, hq, nt, out, r0, r1); break;
        default: down_rows<22>(f, g, blob, planes, fill, hq, nt, out, r0, r1); break;
    }
}

}  // namespace basalt::kernels::cpu
