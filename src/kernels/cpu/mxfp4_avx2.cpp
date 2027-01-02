// src/kernels/cpu/mxfp4_avx2.cpp - MXFP4 multi-token expert rows in AVX2 (mxfp4_avx2_rows.inc) + AVX-VNNI dispatch.
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

#include "basalt/kernels/cpu/expert_layout.hpp"

#define BASALT_MXFP4_VNNI 0
#define BASALT_MXFP4_EXPORT(name) name##_base
#include "mxfp4_avx2_rows.inc"

namespace basalt::kernels::cpu {

bool mxfp4_256_fits(int n_embd, int n_ff) noexcept {
    return n_embd > 0 && n_ff > 0 && n_embd % (2 * QK_MXFP4) == 0 && n_ff % (2 * QK_MXFP4) == 0 && n_embd <= kMaxN &&
           n_ff <= kMaxN;
}

void mxfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_gu_rows_vnni(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1);
    else mxfp4_256_gu_rows_base(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1);
}

void mxfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_down_rows_vnni(w, row_bytes, n, act, nt, out, r0, r1);
    else mxfp4_256_down_rows_base(w, row_bytes, n, act, nt, out, r0, r1);
}

// Column-major sparse W_down. Keep the AVX-512 order of FP32 FMAs within a group and across its half-scales.
// Each pass uses at most eight YMM group sums. Accumulators between groups live in L1.
namespace {
constexpr int kMaxGroups = kMaxN / 32;

inline __m256 e8m0_half_8(const uint8_t* p) {
    const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) p));
    const __m256i normal = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
    const __m256i sub_m = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
    if (_mm256_testz_si256(sub_m, sub_m)) [[likely]] return _mm256_castsi256_ps(normal);
    const __m256i sub = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(normal, sub, sub_m));
}

// The 8 int8 weights of rows [8v, 8v + 8) of a pass, as floats: from the pass's decoded bytes `wi8` (lane v of 16 bytes
// per 128-bit register) in the order the AVX-512 rows convert them.
inline __m256 cvt8(__m128i wi8, int half) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(half ? _mm_srli_si128(wi8, 8) : wi8));
}

template <int NT>
int active_groups(const float* const* ff, int n_groups, uint32_t* masks, int* active_cg, int* union_pop_out = nullptr,
                  int* sum_pop_out = nullptr) {
    const __m256 z = _mm256_setzero_ps();
    int n_active = 0, u_pop = 0, s_pop = 0;
    for (int cg = 0; cg < n_groups; ++cg) {
        uint32_t mask = 0;
        for (int t = 0; t < NT; ++t) {
            const float* fp = ff[t] + cg * 32;
            uint32_t tm = 0;
            for (int q = 0; q < 4; ++q)
                tm |= (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(fp + 8 * q), z, _CMP_NEQ_UQ)) << (8 * q);
            mask |= tm;
            if constexpr (NT > 1) s_pop += std::popcount(tm);
        }
        if (mask != 0) {
            masks[n_active] = mask;
            active_cg[n_active] = cg;
            if constexpr (NT > 1) u_pop += std::popcount(mask);
            ++n_active;
        }
    }
    if (union_pop_out) *union_pop_out = u_pop;
    if (sum_pop_out) *sum_pop_out = s_pop;
    return n_active;
}

template <int NT, int RP>
void rows(const uint8_t* w, int n_embd, int n_ff, const float* const* ff, float* const* out, int r0, int r1) {
    static_assert(RP == 16 || RP == 32 || RP == 64);
    constexpr int V = RP / 8;
    static_assert(NT * V <= 8);
    const int n_groups = n_ff / 32;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256 z = _mm256_setzero_ps();

    uint32_t masks[kMaxGroups];
    int active_cg[kMaxGroups];
    int union_pop = 0, sum_pop = 0;
    const int n_active = active_groups<NT>(ff, n_groups, masks, active_cg, &union_pop, &sum_pop);
    // When tokens' active masks barely overlap, multi-token RP=16/32 runs 2-4 passes over the union of active
    // columns (loading scales and unpacking nibbles 2-4x). Splitting into single-token RP=64 passes is bit-exact
    // and avoids redundant weight passes while keeping batched execution when masks correlate.
    if constexpr (NT > 1) {
        constexpr int kPasses = 64 / RP;
        if (kPasses * union_pop > (sum_pop * 3) / 2) {
            for (int t = 0; t < NT; ++t) rows<1, 64>(w, n_embd, n_ff, ff + t, out + t, r0, r1);
            return;
        }
    }

    constexpr int kPfAhead = 2;
    for (int r_base = r0; r_base < r1; r_base += 64) {
        const size_t ch_byte = (size_t) (r_base >> 6) * 32u;
        const auto pf_group = [&](int idx) {
            const uint8_t* pg = w + (size_t) active_cg[idx] * group_bytes;
            _mm_prefetch((const char*) (pg + (size_t) r_base), _MM_HINT_T0);
            const uint8_t* pcols = pg + (size_t) n_embd + ch_byte;
            uint32_t pm = masks[idx];
            while (pm) {
                const int pj = std::countr_zero(pm);
                pm &= pm - 1;
                _mm_prefetch((const char*) (pcols + (size_t) pj * col_stride), _MM_HINT_T0);
            }
        };
        for (int p = 0; p < 64; p += RP) {
            // rows r_base + p ..: the low nibbles of the column's bytes p.. for the first 32 rows, the high ones of
            // bytes p - 32.. for the last 32
            const int b0 = p & 31, hi_half = p >= 32;
            alignas(32) float acc[NT][RP];
            for (int t = 0; t < NT; ++t)
                for (int v = 0; v < V; ++v) _mm256_store_ps(acc[t] + 8 * v, z);
            if (p == 0) {
                const int prime = n_active < kPfAhead ? n_active : kPfAhead;
                for (int pi = 0; pi < prime; ++pi) pf_group(pi);
            }
            for (int ai = 0; ai < n_active; ++ai) {
                if (p == 0 && ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
                const int cg = active_cg[ai];
                uint32_t mask = masks[ai];
                const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
                const uint8_t* cols = g_ptr + (size_t) n_embd + ch_byte;
                // Keep all group accumulators in explicit register variables so none spill to the stack.
                __m256 g0 = z, g1 = z, g2 = z, g3 = z, g4 = z, g5 = z, g6 = z, g7 = z;
                while (mask) {
                    const int j = std::countr_zero(mask);
                    mask &= mask - 1;
                    const uint8_t* cp = cols + (size_t) j * col_stride;
                    const int col = cg * 32 + j;
                    if constexpr (RP == 64) {
                        static_assert(NT == 1 && V == 8);
                        const __m256 a0 = _mm256_set1_ps(ff[0][col]);
                        const __m128i q0 = _mm_loadu_si128((const __m128i*) cp);
                        const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + 16));
                        const __m128i w0 = _mm_shuffle_epi8(values, _mm_and_si128(q0, m4b));
                        const __m128i w1 = _mm_shuffle_epi8(values, _mm_and_si128(q1, m4b));
                        const __m128i w2 = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q0, 4), m4b));
                        const __m128i w3 = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q1, 4), m4b));
                        g0 = _mm256_fmadd_ps(cvt8(w0, 0), a0, g0);
                        g1 = _mm256_fmadd_ps(cvt8(w0, 1), a0, g1);
                        g2 = _mm256_fmadd_ps(cvt8(w1, 0), a0, g2);
                        g3 = _mm256_fmadd_ps(cvt8(w1, 1), a0, g3);
                        g4 = _mm256_fmadd_ps(cvt8(w2, 0), a0, g4);
                        g5 = _mm256_fmadd_ps(cvt8(w2, 1), a0, g5);
                        g6 = _mm256_fmadd_ps(cvt8(w3, 0), a0, g6);
                        g7 = _mm256_fmadd_ps(cvt8(w3, 1), a0, g7);
                    } else if constexpr (RP == 32) {
                        static_assert(NT == 2 && V == 4);
                        const float f0 = ff[0][col], f1 = ff[1][col];
                        const __m128i q0 = _mm_loadu_si128((const __m128i*) (cp + b0));
                        const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + b0 + 16));
                        const __m128i n0 = hi_half ? _mm_srli_epi16(q0, 4) : q0;
                        const __m128i n1 = hi_half ? _mm_srli_epi16(q1, 4) : q1;
                        const __m128i w0 = _mm_shuffle_epi8(values, _mm_and_si128(n0, m4b));
                        const __m128i w1 = _mm_shuffle_epi8(values, _mm_and_si128(n1, m4b));
                        const __m256 wv0 = cvt8(w0, 0), wv1 = cvt8(w0, 1);
                        const __m256 wv2 = cvt8(w1, 0), wv3 = cvt8(w1, 1);
                        if (f0 != 0.0f) {
                            const __m256 a0 = _mm256_set1_ps(f0);
                            g0 = _mm256_fmadd_ps(wv0, a0, g0);
                            g1 = _mm256_fmadd_ps(wv1, a0, g1);
                            g2 = _mm256_fmadd_ps(wv2, a0, g2);
                            g3 = _mm256_fmadd_ps(wv3, a0, g3);
                        }
                        if (f1 != 0.0f) {
                            const __m256 a1 = _mm256_set1_ps(f1);
                            g4 = _mm256_fmadd_ps(wv0, a1, g4);
                            g5 = _mm256_fmadd_ps(wv1, a1, g5);
                            g6 = _mm256_fmadd_ps(wv2, a1, g6);
                            g7 = _mm256_fmadd_ps(wv3, a1, g7);
                        }
                    } else {
                        static_assert(RP == 16 && V == 2 && (NT == 3 || NT == 4));
                        const __m128i q0 = _mm_loadu_si128((const __m128i*) (cp + b0));
                        const __m128i n0 = hi_half ? _mm_srli_epi16(q0, 4) : q0;
                        const __m128i w0 = _mm_shuffle_epi8(values, _mm_and_si128(n0, m4b));
                        const __m256 wv0 = cvt8(w0, 0), wv1 = cvt8(w0, 1);
                        const __m256 a0 = _mm256_set1_ps(ff[0][col]);
                        const __m256 a1 = _mm256_set1_ps(ff[1][col]);
                        const __m256 a2 = _mm256_set1_ps(ff[2][col]);
                        g0 = _mm256_fmadd_ps(wv0, a0, g0); g1 = _mm256_fmadd_ps(wv1, a0, g1);
                        g2 = _mm256_fmadd_ps(wv0, a1, g2); g3 = _mm256_fmadd_ps(wv1, a1, g3);
                        g4 = _mm256_fmadd_ps(wv0, a2, g4); g5 = _mm256_fmadd_ps(wv1, a2, g5);
                        if constexpr (NT == 4) {
                            const __m256 a3 = _mm256_set1_ps(ff[3][col]);
                            g6 = _mm256_fmadd_ps(wv0, a3, g6); g7 = _mm256_fmadd_ps(wv1, a3, g7);
                        }
                    }
                }
                const uint8_t* sc = g_ptr + (size_t) r_base + (size_t) p;
                if constexpr (RP == 64) {
                    const auto fold1 = [&](int v, __m256 gv) {
                        const __m256 s = e8m0_half_8(sc + 8 * v);
                        _mm256_store_ps(acc[0] + 8 * v, _mm256_fmadd_ps(gv, s, _mm256_load_ps(acc[0] + 8 * v)));
                    };
                    fold1(0, g0); fold1(1, g1); fold1(2, g2); fold1(3, g3);
                    fold1(4, g4); fold1(5, g5); fold1(6, g6); fold1(7, g7);
                } else if constexpr (RP == 32) {
                    const auto fold2 = [&](int v, __m256 gv0, __m256 gv1) {
                        const __m256 s = e8m0_half_8(sc + 8 * v);
                        _mm256_store_ps(acc[0] + 8 * v, _mm256_fmadd_ps(gv0, s, _mm256_load_ps(acc[0] + 8 * v)));
                        _mm256_store_ps(acc[1] + 8 * v, _mm256_fmadd_ps(gv1, s, _mm256_load_ps(acc[1] + 8 * v)));
                    };
                    fold2(0, g0, g4); fold2(1, g1, g5); fold2(2, g2, g6); fold2(3, g3, g7);
                } else {
                    const auto foldn = [&](int v, __m256 gv0, __m256 gv1, __m256 gv2, [[maybe_unused]] __m256 gv3) {
                        const __m256 s = e8m0_half_8(sc + 8 * v);
                        _mm256_store_ps(acc[0] + 8 * v, _mm256_fmadd_ps(gv0, s, _mm256_load_ps(acc[0] + 8 * v)));
                        _mm256_store_ps(acc[1] + 8 * v, _mm256_fmadd_ps(gv1, s, _mm256_load_ps(acc[1] + 8 * v)));
                        _mm256_store_ps(acc[2] + 8 * v, _mm256_fmadd_ps(gv2, s, _mm256_load_ps(acc[2] + 8 * v)));
                        if constexpr (NT == 4)
                            _mm256_store_ps(acc[3] + 8 * v, _mm256_fmadd_ps(gv3, s, _mm256_load_ps(acc[3] + 8 * v)));
                    };
                    foldn(0, g0, g2, g4, g6);
                    foldn(1, g1, g3, g5, g7);
                }
            }
            for (int t = 0; t < NT; ++t) {
                float* dst = out[t] + r_base + p;
                for (int v = 0; v < V; ++v) _mm256_storeu_ps(dst + 8 * v, _mm256_load_ps(acc[t] + 8 * v));
            }
        }
    }
}
}  // namespace

void mxfp4_256_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t = 0; t < nt; t += 4) {
        switch (nt - t) {
            case 1: rows<1, 64>(w_colmajor, n_embd, n_ff, ff + t, out + t, r0, r1); break;
            case 2: rows<2, 32>(w_colmajor, n_embd, n_ff, ff + t, out + t, r0, r1); break;
            case 3: rows<3, 16>(w_colmajor, n_embd, n_ff, ff + t, out + t, r0, r1); break;
            default: rows<4, 16>(w_colmajor, n_embd, n_ff, ff + t, out + t, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
