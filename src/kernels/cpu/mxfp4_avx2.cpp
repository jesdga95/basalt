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


// ---- anaelith: sparse W_down over the column-major layout (mxfp4_permute_down_colmajor) in AVX2 ----
// The AVX-512 rows' algorithm (mxfp4_avx512.cpp) on 256-bit lanes, for hosts without AVX-512 (the Olares One's Core
// Ultra 9 275HX): a group's active columns accumulate per row in FP32, w * h for each column in order, then the group's
// sum takes the row's E8M0 half-scale. Every output lane runs the same fused multiply-adds in the same order as the
// AVX-512 rows, so the result is bit for bit the same. With 16 YMM registers a 64-row block runs in passes of RP rows
// (RP / 8 registers a token for the group sums; the block's sums live in L1 between groups).
namespace sparse256 {
constexpr int kMaxN = 16384;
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
int active_groups(const float* const* ff, int n_groups, uint32_t* masks, int* active_cg) {
    const __m256 z = _mm256_setzero_ps();
    int n_active = 0;
    for (int cg = 0; cg < n_groups; ++cg) {
        uint32_t mask = 0;
        for (int t = 0; t < NT; ++t) {
            const float* fp = ff[t] + cg * 32;
            for (int q = 0; q < 4; ++q)
                mask |= (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(fp + 8 * q), z, _CMP_NEQ_UQ)) << (8 * q);
        }
        if (mask != 0) {
            masks[n_active] = mask;
            active_cg[n_active] = cg;
            ++n_active;
        }
    }
    return n_active;
}

template <int NT, int RP>
void rows(const uint8_t* w, int n_embd, int n_ff, const float* const* ff, float* const* out, int r0, int r1) {
    static_assert(RP == 8 || RP == 16 || RP == 32 || RP == 64, "a pass is 8, 16, 32 or 64 rows");
    constexpr int V = RP / 8;
    const int n_groups = n_ff / 32;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256 z = _mm256_setzero_ps();

    uint32_t masks[kMaxGroups];
    int active_cg[kMaxGroups];
    const int n_active = active_groups<NT>(ff, n_groups, masks, active_cg);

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
                __m256 g[NT][V];
                for (int t = 0; t < NT; ++t)
                    for (int v = 0; v < V; ++v) g[t][v] = z;
                while (mask) {
                    const int j = std::countr_zero(mask);
                    mask &= mask - 1;
                    const uint8_t* cp = cols + (size_t) j * col_stride;
                    const int col = cg * 32 + j;
                    __m256 a[NT];
                    for (int t = 0; t < NT; ++t) a[t] = _mm256_set1_ps(ff[t][col]);
                    if constexpr (RP == 64) {
                        const __m128i q0 = _mm_loadu_si128((const __m128i*) cp);
                        const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + 16));
                        const __m128i wq[4] = {
                            _mm_shuffle_epi8(values, _mm_and_si128(q0, m4b)),
                            _mm_shuffle_epi8(values, _mm_and_si128(q1, m4b)),
                            _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q0, 4), m4b)),
                            _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q1, 4), m4b))};
                        for (int v = 0; v < 8; ++v) {
                            const __m256 wv = cvt8(wq[v >> 1], v & 1);
                            for (int t = 0; t < NT; ++t) g[t][v] = _mm256_fmadd_ps(wv, a[t], g[t][v]);
                        }
                    } else {
                        __m128i q;
                        if constexpr (RP == 8) q = _mm_loadl_epi64((const __m128i*) (cp + b0));
                        else q = _mm_loadu_si128((const __m128i*) (cp + b0));
                        __m128i nib = hi_half ? _mm_srli_epi16(q, 4) : q;
                        const __m128i w0 = _mm_shuffle_epi8(values, _mm_and_si128(nib, m4b));
                        __m128i w1 = w0;
                        if constexpr (RP == 32) {
                            const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + b0 + 16));
                            nib = hi_half ? _mm_srli_epi16(q1, 4) : q1;
                            w1 = _mm_shuffle_epi8(values, _mm_and_si128(nib, m4b));
                        }
                        for (int v = 0; v < V; ++v) {
                            const __m256 wv = cvt8(v < 2 ? w0 : w1, v & 1);
                            for (int t = 0; t < NT; ++t) g[t][v] = _mm256_fmadd_ps(wv, a[t], g[t][v]);
                        }
                    }
                }
                const uint8_t* sc = g_ptr + (size_t) r_base + (size_t) p;
                for (int v = 0; v < V; ++v) {
                    const __m256 s = e8m0_half_8(sc + 8 * v);
                    for (int t = 0; t < NT; ++t)
                        _mm256_store_ps(acc[t] + 8 * v, _mm256_fmadd_ps(g[t][v], s, _mm256_load_ps(acc[t] + 8 * v)));
                }
            }
            for (int t = 0; t < NT; ++t) {
                float* dst = out[t] + r_base + p;
                for (int v = 0; v < V; ++v) _mm256_storeu_ps(dst + 8 * v, _mm256_load_ps(acc[t] + 8 * v));
            }
        }
    }
}
}  // namespace sparse256

void mxfp4_256_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    constexpr int kSparseMaxT = 6;
    for (int t0 = 0; t0 < nt; t0 += kSparseMaxT) {
        const int k = nt - t0 < kSparseMaxT ? nt - t0 : kSparseMaxT;
        const float* const* f = ff + t0;
        float* const* o = out + t0;
        switch (k) {   // the group sums of a pass: at most 12 YMM registers
            case 1: sparse256::rows<1, 64>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
            case 2: sparse256::rows<2, 32>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
            case 3: sparse256::rows<3, 32>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
            case 4: sparse256::rows<4, 16>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
            case 5: sparse256::rows<5, 16>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
            default: sparse256::rows<6, 16>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
