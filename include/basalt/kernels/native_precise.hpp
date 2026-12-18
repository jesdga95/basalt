// include/basalt/kernels/native_precise.hpp - the pinned arithmetic of the routed-expert decode path: one
// IEEE-754 result per operation, the same bits on the CPU and on both GPU paths.
//
// WHY: the three expert paths (the card's own GPU, the peer card, the CPU pool) each formed their q8_1 activation
// blocks and their MXFP4 row products with different float arithmetic - an approximate divide and a
// round-half-away-from-zero on one path, a div.rn with the same rounding on another, a reciprocal scale and an
// uncapped round-to-nearest-even on the CPU - so the same expert's output differed in bits depending on which
// device computed it, and expert placement became visible in the logits.  Everything a precise path computes goes
// through the functions below: mul, div and fma are each exactly one rounded operation (the explicit intrinsics
// on the device, the plain operators and std::fma on the host, whose translation units carry no fast-math), the
// code rounding is round-to-nearest-even on both, the block amax is the order-free fmaxf fold, and the block sum
// is the xor-butterfly tree the GPU warps run, spelled over a 32-float array on the CPU.
//
// THE TRANSLATION UNITS MATTER.  A probe (nvcc, sm_120) shows that --use_fast_math's -ftz flushes subnormal
// results of the explicit _rn intrinsics - and of fmaxf - to zero, while the CPU keeps them.  The precise
// kernels therefore live in translation units WITHOUT --use_fast_math (iq_kernels.cu and the CPU kernels), where
// every function below is bit-identical to its host counterpart, subnormal blocks included.  Do not call these
// from a fast-math translation unit.
#pragma once

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define PRECISE_HD __host__ __device__
#else
#define PRECISE_HD
#endif

namespace basalt::kernels {

// ---------------------------------------------------------------- one rounded operation

PRECISE_HD inline float precise_mul(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

PRECISE_HD inline float precise_div(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

PRECISE_HD inline float precise_fma(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

namespace detail {
/// An fp32 constant from its bits: the pinned coefficients below are hex on purpose, so no decimal rewrite can
/// move them by an ulp unnoticed.
PRECISE_HD inline float f32_from_bits(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
}  // namespace detail

// ---------------------------------------------------------------- the q8_1 block quantizer

/// The canonical block amax: the fmaxf fold of |x|.  fmaxf is exact, so the result is the largest non-NaN |x| -
/// order-free, whatever fold shape runs it (the GPU's warp butterfly, the CPU's scalar loop, the test's) - and a
/// NaN survives only when every value is NaN, fmaxf returning its non-NaN operand otherwise.  n >= 1.
PRECISE_HD inline float precise_amax(const float* x, int n) {
    float a = fabsf(x[0]);
    for (int i = 1; i < n; ++i) a = fmaxf(a, fabsf(x[i]));
    return a;
}

/// The canonical block scale.  d = q8_1_finite(div.rn(amax, 127)) in fp32; the codes are formed against that fp32
/// d through its reciprocal id, while a reader reconstructs with f32_from_f16 of the STORED fp16 bits - the same
/// bits on every path.  The two can differ (the fp16 rounding of d), and the block is then scaled by what its
/// stored bits say, deterministically.  An amax of 0 gives d = 0 and id = inf; a NaN amax (an all-NaN block)
/// gives a NaN d and id - every code is 0 in both cases (the guard in precise_q8_code).
struct precise_q8_scale {
    float d;        ///< the fp32 scale the codes were formed against
    float id;       ///< div.rn(1, d): inf when d is 0, NaN when d is NaN
    uint16_t bits;  ///< the stored fp16 bits of d
};

PRECISE_HD inline precise_q8_scale precise_q8_d(const float amax) {
    const float d = q8_1_finite(precise_div(amax, 127.0f));
    return {d, precise_div(1.0f, d), f16_from_f32(d)};
}

/// The canonical q8 code of `xi` for the reciprocal scale `id`: clamp(round-even(mul.rn(xi, id)), [-127, 127]).
/// The NaN guard comes first: a NaN xi, or a NaN quotient (0 * inf when d is 0), is code 0 - that covers the
/// all-zero block (amax 0, every value 0) as well.  A quotient at or past +-127.5 saturates to +-127, which also
/// catches +-inf (a d so small that id is inf, with xi not 0).  In between, round-to-nearest-even:
/// __float2int_rn on the device, std::nearbyintf on the host - the same ties-to-even result either way.
PRECISE_HD inline int8_t precise_q8_code(const float xi, const float id) {
    const float q = precise_mul(xi, id);
    if (xi != xi || q != q) return 0;
    if (q >= 127.5f) return 127;
    if (q <= -127.5f) return -127;
#if defined(__CUDA_ARCH__)
    return (int8_t) __float2int_rn(q);
#else
    return (int8_t) std::nearbyintf(q);
#endif
}

/// The stored ds word of a q8_1 block: d's bits in the low half, the sum's in the high half (the block's
/// little-endian layout, half2 ds).
PRECISE_HD inline uint32_t precise_ds_bits(uint16_t dbits, uint16_t sbits) {
    return (uint32_t) dbits | ((uint32_t) sbits << 16);
}

/// The canonical 32-value block sum: the xor-butterfly tree (offsets 16, 8, 4, 2, 1) the GPU warps run, spelled
/// over a 32-float array - s[i] += s[i + o] for i < o, offsets in that order.  The association is the warp
/// butterfly's exactly, so every path that sums a block gets the same bits; store them through q8_1_finite and
/// f16_from_f32 like every other q8_1 writer does.
PRECISE_HD inline float precise_block_sum(float* s) {
    for (int o = 16; o > 0; o >>= 1)
        for (int i = 0; i < o; ++i) s[i] += s[i + o];
    return s[0];
}

// ---------------------------------------------------------------- the pinned tanh

/// tanh to within 2 ulp over the whole domain, every operation one of the pinned ones above - the two-branch
/// fit validated against the true function (its coefficients are pinned as fp32 bit patterns below).  a = |x|:
/// a NaN goes back as it came (the squared-ReLU caller maps it to +0 like every other non-positive value);
/// a >= 9 saturates to copysign(1, x); a < 0.5 is the odd polynomial a * P_small(a * a); between, the
/// exponential branch reduces z = 2a by n = round-even(z * log2e) with the two-part ln2 (Cody-Waite), evaluates
/// exp of the remainder with P_exp, scales by 2^n through the exponent field, and forms (E - 1) / (E + 1).
PRECISE_HD inline float tanh_pinned(const float x) {
    if (x != x) return x;
    const float a = fabsf(x);
    if (a >= 9.0f) return copysignf(1.0f, x);
    if (a < 0.5f) {
        // P_small, deg 5, high to low: tanh(a) / a on [0, 0.5)
        const float t = precise_mul(a, a);
        float p = detail::f32_from_bits(0xbbd9e7cd);
        p = precise_fma(p, t, detail::f32_from_bits(0x3cae78ac));
        p = precise_fma(p, t, detail::f32_from_bits(0xbd5cc4bc));
        p = precise_fma(p, t, detail::f32_from_bits(0x3e088787));
        p = precise_fma(p, t, detail::f32_from_bits(0xbeaaaaa8));
        p = precise_fma(p, t, detail::f32_from_bits(0x3f800000));
        return copysignf(precise_mul(a, p), x);
    }
    // The exponential branch: z = 2a in [1, 18), w = z * log2e, n = round-even(w) in [1, 26].
    const float z = precise_mul(a, 2.0f);
    const float w = precise_mul(z, detail::f32_from_bits(0x3fb8aa3b));   // log2e
    int n;
    float nf;
#if defined(__CUDA_ARCH__)
    n = __float2int_rn(w);
    nf = (float) n;
#else
    nf = std::nearbyintf(w);
    n = (int) nf;
#endif
    const float f1 = precise_fma(-nf, detail::f32_from_bits(0x3f317218), z);   // ln2_hi
    const float f2 = precise_fma(-nf, detail::f32_from_bits(0xb102e308), f1);  // ln2_lo
    // P_exp, deg 7, high to low: exp(f2) on [-ln2/2, ln2/2]
    float e = detail::f32_from_bits(0x394f3f14);
    e = precise_fma(e, f2, detail::f32_from_bits(0x3ab6ccee));
    e = precise_fma(e, f2, detail::f32_from_bits(0x3c08898a));
    e = precise_fma(e, f2, detail::f32_from_bits(0x3d2aaa3b));
    e = precise_fma(e, f2, detail::f32_from_bits(0x3e2aaaaa));
    e = precise_fma(e, f2, detail::f32_from_bits(0x3f000000));
    e = precise_fma(e, f2, detail::f32_from_bits(0x3f800000));
    e = precise_fma(e, f2, detail::f32_from_bits(0x3f800000));
    uint32_t eb;
    std::memcpy(&eb, &e, 4);
    eb += (uint32_t) (n << 23);   // 2^n through the exponent field; ef is normal here, the sum cannot reach the sign bit
    float E;
    std::memcpy(&E, &eb, 4);
    const float r = precise_div(E - 1.0f, E + 1.0f);
    return copysignf(r, x);
}

/// The squared ReLU of the pinned decode path (a gateless expert's activation): h = (cap * tanh(u / cap))^2, the
/// clamp a ternary rather than fmaxf so the +-0 and NaN cases pin to +0 like every other non-positive value.  The
/// card's fused relu2 kernel (iq_kernels.cu) and the CPU pool's gateless branch run this same expression, so the
/// h floats - and the blocks quantized from them - are the same bits on both.
PRECISE_HD inline float relu2_pinned(const float u, const float cap) {
    const float v = precise_mul(cap, tanh_pinned(precise_div(u, cap)));
    const float r = v > 0.0f ? v : 0.0f;
    return precise_mul(r, r);
}

}  // namespace basalt::kernels
