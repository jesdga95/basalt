// src/kernels/cpu/mxfp4_avx2.cpp - MXFP4 multi-token expert rows in AVX2 (mxfp4_avx2_rows.inc) + AVX-VNNI dispatch.
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"
#include "basalt/kernels/native_precise.hpp"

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

void quantize_q8_0_precise_avx2(const float* x, void* dst, int64_t n) {
    auto* out = (uint8_t*) dst;
    for (int64_t b = 0; b < n; b += 32, out += sizeof(block_q8_0)) {
        __m256 v[4], mx = _mm256_set1_ps(-1.f);
        for (int i = 0; i < 4; ++i) {
            v[i] = _mm256_loadu_ps(x + b + i * 8);
            // MAX returns its second operand for NaN. A negative maximum means all NaNs.
            mx = _mm256_max_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), v[i]), mx);
        }
        __m128 m = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        const float a = _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)));
        const auto scale = precise_q8_d(a < 0 ? basalt::kernels::detail::f32_from_bits(0x7fc00000u) : a);
        std::memcpy(out, &scale.bits, 2);
        __m256i codes[4];
        for (int i = 0; i < 4; ++i) {
            __m256 q = _mm256_mul_ps(v[i], _mm256_set1_ps(scale.id));
            q = _mm256_and_ps(q, _mm256_cmp_ps(q, q, _CMP_ORD_Q));
            q = _mm256_min_ps(_mm256_max_ps(q, _mm256_set1_ps(-127.f)), _mm256_set1_ps(127.f));
            codes[i] = _mm256_cvtps_epi32(q);
        }
        const __m256i bytes = _mm256_packs_epi16(_mm256_packs_epi32(codes[0], codes[1]), _mm256_packs_epi32(codes[2], codes[3]));
        _mm256_storeu_si256((__m256i*) (out + 2), _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0,4,1,5,2,6,3,7)));
    }
}

// Same two polynomials and explicit roundings as tanh_pinned. Negative and NaN
// inputs contribute zero after the squared ReLU, so only the positive half is needed.
static __m256 relu2_positive(__m256 u, __m256 capv) {
    const __m256 one = _mm256_set1_ps(1.f);
    const __m256 a = _mm256_min_ps(_mm256_max_ps(_mm256_div_ps(u, capv), _mm256_setzero_ps()), _mm256_set1_ps(9.f));
    const __m256 as = _mm256_min_ps(a, _mm256_set1_ps(0.5f));
    const __m256 t = _mm256_mul_ps(as, as);
    __m256 p = _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0xbbd9e7cdu));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0x3cae78acu)));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0xbd5cc4bcu)));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0x3e088787u)));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0xbeaaaaa8u)));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0x3f800000u)));
    const __m256 zs = _mm256_add_ps(a, a);
    const __m256 ws = _mm256_mul_ps(zs, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0x3fb8aa3bu)));
    const __m256i n = _mm256_cvtps_epi32(ws);
    const __m256 negnf = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_cvtepi32_ps(n));
    const __m256 f1 = _mm256_fmadd_ps(negnf, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0x3f317218u)), zs);
    const __m256 f2 = _mm256_fmadd_ps(negnf, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0xb102e308u)), f1);
    __m256 e = _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0x394f3f14u));
    e = _mm256_fmadd_ps(e, f2, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0x3ab6cceeu)));
    e = _mm256_fmadd_ps(e, f2, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0x3c08898au)));
    e = _mm256_fmadd_ps(e, f2, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0x3d2aaa3bu)));
    e = _mm256_fmadd_ps(e, f2, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0x3e2aaaaau)));
    e = _mm256_fmadd_ps(e, f2, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0x3f000000u)));
    e = _mm256_fmadd_ps(e, f2, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0x3f800000u)));
    e = _mm256_fmadd_ps(e, f2, _mm256_set1_ps(basalt::kernels::detail::f32_from_bits(0x3f800000u)));
    __m256i eb = _mm256_castps_si256(e);
    eb = _mm256_add_epi32(eb, _mm256_slli_epi32(n, 23));
    const __m256 E = _mm256_castsi256_ps(eb);
    const __m256 r = _mm256_div_ps(_mm256_sub_ps(E, one), _mm256_add_ps(E, one));
    const __m256 large = _mm256_blendv_ps(r, one, _mm256_cmp_ps(a, _mm256_set1_ps(9.f), _CMP_GE_OQ));
    const __m256 th = _mm256_blendv_ps(large, _mm256_mul_ps(as, p), _mm256_cmp_ps(a, _mm256_set1_ps(0.5f), _CMP_LT_OQ));
    const __m256 v = _mm256_mul_ps(capv, th);
    return _mm256_mul_ps(v, v);
}

void relu2_pinned_avx2(float* x, int n, float cap) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(x + i, relu2_positive(_mm256_loadu_ps(x + i), _mm256_set1_ps(cap)));
    for (; i < n; ++i) x[i] = relu2_pinned(x[i], cap);
}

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

}  // namespace basalt::kernels::cpu
