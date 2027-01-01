// src/core/mongrelkv_layouts.cpp - High-throughput model-specific MongrelKV layout converters:
// direct wire->Gemma4 F16/F8/NVFP4 packing (with optional on-the-fly FP64 RoPE & F16C acceleration),
// direct Qwen4 QSA F16->F16 paged scatter & Q8_0/INT8 streaming pack, and cache-blocked parallel
// GDN state/conv + PLE conv transposes with single-pass inline finiteness checking.
#include "basalt/core/mongrelkv.hpp"
#include "basalt/core/mongrelkv_parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace basalt::core {
namespace {

inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline int8_t u8_to_i8(uint8_t u) {
    int8_t s = 0;
    std::memcpy(&s, &u, 1u);
    return s;
}

inline bool f16_to_f32_finite_inline(uint16_t h, float& out) {
    if ((h & 0x7C00u) == 0x7C00u) return false;
    const uint32_t sign = static_cast<uint32_t>(h >> 15u) << 31u;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t frac = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t e = 0u;
            uint32_t fl = frac;
            while ((fl & 0x0400u) == 0u) {
                fl <<= 1u;
                ++e;
            }
            fl &= 0x03FFu;
            bits = sign | ((127u - 15u + 1u - e) << 23u) | (fl << 13u);
        }
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (frac << 13u);
    }
    std::memcpy(&out, &bits, sizeof(out));
    return true;
}

// Bit-exact IEEE-754 binary32 -> binary16 round-to-nearest-even matching mk_f32_to_f16_finite().
inline bool f32_to_f16_finite_scalar(float val, uint16_t& out) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &val, sizeof(bits));
    const uint32_t exp = (bits >> 23u) & 0xFFu;
    if (exp == 0xFFu) return false;  // NaN or Inf
    const uint16_t sign = static_cast<uint16_t>(((bits >> 31u) & 1u) << 15u);
    const uint32_t frac = bits & 0x007FFFFFu;
    const int32_t unb = static_cast<int32_t>(exp) - 127 + 15;
    if (unb >= 0x1F) return false;  // overflow
    if (unb <= 0) {
        if (unb < -10) {
            out = sign;
            return true;
        }
        const uint32_t mant = frac | 0x00800000u;
        const unsigned shift = static_cast<unsigned>(14 - unb);
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t out_mant = mant >> shift;
        const uint32_t rem = mant & rem_mask;
        if (rem > half_lsb || (rem == half_lsb && (out_mant & 1u) == 1u)) {
            out_mant += 1u;
        }
        out = static_cast<uint16_t>(sign | static_cast<uint16_t>(out_mant));
        return true;
    }
    uint16_t h_exp = static_cast<uint16_t>(unb);
    uint16_t h_frac = static_cast<uint16_t>(frac >> 13u);
    const uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_frac & 1u) == 1u)) {
        h_frac = static_cast<uint16_t>(h_frac + 1u);
        if (h_frac == 0x0400u) {
            h_frac = 0u;
            h_exp = static_cast<uint16_t>(h_exp + 1u);
            if (h_exp >= 0x1Fu) return false;
        }
    }
    out = static_cast<uint16_t>(sign | static_cast<uint16_t>(h_exp << 10u) | h_frac);
    return true;
}

#if defined(__x86_64__) || defined(_M_X64)
struct X86SimdCaps {
    bool avx_f16c = false;
    bool avx2_f16c = false;
};

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("xsave")))
#endif
inline uint64_t read_xcr0_u64() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t eax = 0u, edx = 0u;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return (static_cast<uint64_t>(edx) << 32u) | eax;
#endif
}

X86SimdCaps detect_x86_simd_caps() {
    X86SimdCaps caps;
#if defined(_MSC_VER)
    int info1[4] = {}, info7[4] = {};
    __cpuid(info1, 1);
    const bool osxsave = (info1[2] & (1 << 27)) != 0;
    const bool avx = (info1[2] & (1 << 28)) != 0;
    const bool f16c = (info1[2] & (1 << 29)) != 0;
    if (!osxsave || !avx || !f16c) return caps;
    if ((read_xcr0_u64() & 0x6ull) != 0x6ull) return caps;
    caps.avx_f16c = true;
    __cpuidex(info7, 7, 0);
    caps.avx2_f16c = (info7[1] & (1 << 5)) != 0;
#else
    unsigned eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) return caps;
    const bool osxsave = (ecx & (1u << 27u)) != 0u;
    const bool avx = (ecx & (1u << 28u)) != 0u;
    const bool f16c = (ecx & (1u << 29u)) != 0u;
    if (!osxsave || !avx || !f16c) return caps;
    if ((read_xcr0_u64() & 0x6ull) != 0x6ull) return caps;
    caps.avx_f16c = true;
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) != 0) {
        caps.avx2_f16c = (ebx & (1u << 5u)) != 0u;
    }
#endif
    return caps;
}

const X86SimdCaps& x86_simd_caps() {
    static const X86SimdCaps caps = detect_x86_simd_caps();
    return caps;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx,f16c")))
#endif
bool f32_to_f16_finite_row_f16c(const float* src, int n, uint16_t* dst) {
    const __m128i exp_mask = _mm_set1_epi16(0x7C00);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i nonfin = _mm_cmpeq_epi16(_mm_and_si128(h, exp_mask), exp_mask);
        if (_mm_movemask_epi8(nonfin) != 0) return false;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
    for (; i < n; ++i) {
        if (!f32_to_f16_finite_scalar(src[i], dst[i])) return false;
    }
    return true;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,f16c")))
#endif
bool bf16_to_f16_finite_row_avx2_f16c(const uint8_t* src_le, int n, uint16_t* dst) {
    const __m128i exp_mask = _mm_set1_epi16(0x7C00);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_le + static_cast<size_t>(i) * 2u));
        const __m256i f32_bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
        const __m128i h = _mm256_cvtps_ph(_mm256_castsi256_ps(f32_bits),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i nonfin = _mm_cmpeq_epi16(_mm_and_si128(h, exp_mask), exp_mask);
        if (_mm_movemask_epi8(nonfin) != 0) return false;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
    for (; i < n; ++i) {
        const uint16_t b = read_u16_le(src_le + static_cast<size_t>(i) * 2u);
        if ((b & 0x7F80u) == 0x7F80u) return false;
        const uint32_t u = static_cast<uint32_t>(b) << 16u;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        if (!f32_to_f16_finite_scalar(f, dst[i])) return false;
    }
    return true;
}
#endif

inline bool f32_to_f16_finite_row(const float* src, int n, uint16_t* dst) {
#if defined(__x86_64__) || defined(_M_X64)
    if (x86_simd_caps().avx_f16c) return f32_to_f16_finite_row_f16c(src, n, dst);
#endif
    for (int i = 0; i < n; ++i) {
        if (!f32_to_f16_finite_scalar(src[i], dst[i])) return false;
    }
    return true;
}

inline bool bf16_to_f16_finite_row(const uint8_t* src_le, int n, uint16_t* dst) {
#if defined(__x86_64__) || defined(_M_X64)
    if (x86_simd_caps().avx2_f16c) return bf16_to_f16_finite_row_avx2_f16c(src_le, n, dst);
#endif
    for (int i = 0; i < n; ++i) {
        const uint16_t b = read_u16_le(src_le + static_cast<size_t>(i) * 2u);
        if ((b & 0x7F80u) == 0x7F80u) return false;
        const uint32_t u = static_cast<uint32_t>(b) << 16u;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        if (!f32_to_f16_finite_scalar(f, dst[i])) return false;
    }
    return true;
}

// Fast bit-exact host-side E4M3FN quantization matching CUDA __nv_fp8_e4m3 & kv_fp4.cuh (finite-only, max 448.0f).
// Checks finiteness inline and returns false on NaN/Inf.
inline bool f32_to_e4m3_finite_checked(float x, uint8_t& out) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t exp_raw = (u >> 23u) & 0xFFu;
    if (exp_raw == 0xFFu) return false;  // NaN or Inf
    const uint8_t sign = static_cast<uint8_t>((u >> 24u) & 0x80u);
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag == 0u) {
        out = sign;
        return true;
    }
    if (mag >= 0x43E00000u) {  // >= 448.0f
        out = static_cast<uint8_t>(sign | 0x7Eu);
        return true;
    }
    const int exp_unb = static_cast<int>(exp_raw) - 127;
    const uint32_t frac = mag & 0x007FFFFFu;
    if (exp_unb < -6) {
        // Subnormal E4M3 range (ax < 2^-6 = 1/64, step = 2^-9 = 1/512, ties-to-even).
        if (exp_unb < -10) {
            out = sign;
            return true;
        }
        const uint32_t mant = frac | 0x00800000u;
        const unsigned shift = static_cast<unsigned>(14 - exp_unb);  // 21..24
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t q = mant >> shift;
        const uint32_t rem = mant & mask;
        if (rem > half || (rem == half && (q & 1u) == 1u)) ++q;
        if (q >= 8u) {
            out = static_cast<uint8_t>(sign | 0x08u);
        } else {
            out = static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
        }
        return true;
    }
    int e = exp_unb + 7;  // 1..15
    uint32_t m = frac >> 20u;
    const uint32_t rem = frac & 0x000FFFFFu;
    if (rem > 0x00080000u || (rem == 0x00080000u && (m & 1u) == 1u)) {
        ++m;
        if (m == 8u) {
            m = 0u;
            ++e;
        }
    }
    if (e >= 15) {
        e = 15;
        if (m > 6u) m = 6u;
    }
    out = static_cast<uint8_t>(sign | static_cast<uint8_t>(e << 3) | static_cast<uint8_t>(m & 7u));
    return true;
}

inline uint8_t f32_to_e4m3_finite_unchecked(float x) {
    uint8_t b = 0u;
    (void) f32_to_e4m3_finite_checked(x, b);
    return b;
}

inline float e4m3_to_f32(uint8_t b) {
    const int sign = (b & 0x80u) ? -1 : 1;
    const int e = (b >> 3) & 0x0Fu;
    const int m = b & 0x07u;
    if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
    if (e == 0) return static_cast<float>(sign) * (static_cast<float>(m) * (1.0f / 512.0f));
    return static_cast<float>(sign) * std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
}

// Host mirror of basalt::kernels::kv4_group_scale / kv4_group_code (kv_fp4.cuh, bit-exact).
inline uint8_t kv4_group_scale_host(float amax) {
    const float floored = amax > (6.0f * 0.001953125f) ? amax : (6.0f * 0.001953125f);
    return f32_to_e4m3_finite_unchecked(floored / 6.0f);
}

inline uint8_t kv4_group_code_host(float v, float scale) {
    float q = scale > 0.0f ? (v / scale) : 0.0f;
    if (q < -6.0f) q = -6.0f;
    if (q > 6.0f) q = 6.0f;
    const float a = std::fabs(q);
    uint8_t m = 7u;
    if (a <= 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a <= 2.5f) m = 4u;
    else if (a < 3.5f) m = 5u;
    else if (a <= 5.0f) m = 6u;
    uint32_t bits = 0u;
    std::memcpy(&bits, &q, sizeof(bits));
    return static_cast<uint8_t>(m | ((bits >> 31u) << 3u));
}

void fwht256(float* v) {
    for (int step = 1; step < 256; step <<= 1) {
        for (int i = 0; i < 256; i += step * 2) {
            for (int j = 0; j < step; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    for (int i = 0; i < 256; ++i) v[i] *= 0.0625f;
}

inline bool pack_f32_head_already_finite_f4(float* work, int hd, bool apply_hadamard256, uint8_t* dst) {
    if (apply_hadamard256 && hd == 256) fwht256(work);
    const int n_groups = hd / 16;
    uint8_t* scales = dst + (hd / 2);
    for (int g = 0; g < n_groups; ++g) {
        const float* grp = work + g * 16;
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(grp[i]));
        const uint8_t sc = kv4_group_scale_host(amax);
        const float s = e4m3_to_f32(sc);
        scales[g] = sc;
        for (int i = 0; i < 8; ++i) {
            const uint8_t lo = kv4_group_code_host(grp[2 * i], s);
            const uint8_t hi = kv4_group_code_host(grp[2 * i + 1], s);
            dst[g * 8 + i] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4u));
        }
    }
    return true;
}

inline bool pack_f32_head_inline(const float* src, int hd, Gemma4KvPacking fmt, bool apply_hadamard256,
                                 uint8_t* dst, std::string& err) {
    if (fmt == Gemma4KvPacking::F16) {
        if (!f32_to_f16_finite_row(src, hd, reinterpret_cast<uint16_t*>(dst))) {
            err = "mongrelkv: non-finite or overflowing FP16 value while packing Gemma 4 KV row";
            return false;
        }
        return true;
    }
    if (fmt == Gemma4KvPacking::F8) {
        for (int i = 0; i < hd; ++i) {
            if (!f32_to_e4m3_finite_checked(src[i], dst[i])) {
                err = "mongrelkv: non-finite value while packing Gemma 4 F8 KV row";
                return false;
            }
        }
        return true;
    }
    float work[512];
    for (int i = 0; i < hd; ++i) {
        if (!std::isfinite(src[i])) {
            err = "mongrelkv: non-finite value while packing Gemma 4 F4 KV row";
            return false;
        }
        work[i] = src[i];
    }
    return pack_f32_head_already_finite_f4(work, hd, apply_hadamard256, dst);
}

// Decode one head vector [hd] (hd in {256, 512}, multiple of 32) from MKKV wire bytes into L1 float buffer.
inline bool decode_mkkv_wire_head_to_f32(const uint8_t* data, const uint8_t* scales_f16, mk_mkkv_quant_t quant,
                                         size_t head_vec_idx, int hd, float* out, std::string& err) {
    const size_t elem_off = head_vec_idx * static_cast<size_t>(hd);
    if (quant == MK_MKKV_QUANT_BF16) {
        const uint8_t* p = data + elem_off * 2u;
        for (int i = 0; i < hd; ++i) {
            const uint16_t b = read_u16_le(p + static_cast<size_t>(i) * 2u);
            if ((b & 0x7F80u) == 0x7F80u) {
                err = "mongrelkv: non-finite BF16 element in MKKV wire";
                return false;
            }
            const uint32_t u = static_cast<uint32_t>(b) << 16u;
            std::memcpy(&out[i], &u, sizeof(float));
        }
        return true;
    }
    const size_t grp_off = elem_off / 32u;
    const size_t n_groups = static_cast<size_t>(hd) / 32u;
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        const uint8_t* dp = data + elem_off;
        const uint8_t* sp = scales_f16 + grp_off * 2u;
        for (size_t g = 0u; g < n_groups; ++g) {
            const uint16_t s_bits = read_u16_le(sp + g * 2u);
            if ((s_bits & 0x7C00u) == 0x7C00u) {
                err = "mongrelkv: non-finite FP16 scale in MKKV int8_g32";
                return false;
            }
            if ((s_bits & 0x8000u) != 0u) {
                err = "mongrelkv: negative FP16 scale in MKKV int8_g32";
                return false;
            }
            float scale = 0.0f;
            if (!f16_to_f32_finite_inline(s_bits, scale)) {
                err = "mongrelkv: non-finite FP16 scale in MKKV int8_g32";
                return false;
            }
            const uint8_t* gd = dp + g * 32u;
            float* dst = out + g * 32u;
            for (size_t j = 0u; j < 32u; ++j) {
                const int8_t q = u8_to_i8(gd[j]);
                if (q == INT8_MIN || (s_bits == 0u && q != 0)) {
                    err = "mongrelkv: non-canonical int8_g32 element in MKKV wire";
                    return false;
                }
                const float v = static_cast<float>(q) * scale;
                if (!std::isfinite(v)) {
                    err = "mongrelkv: non-finite dequantized int8_g32 value";
                    return false;
                }
                dst[j] = v;
            }
        }
        return true;
    }
    if (quant == MK_MKKV_QUANT_INT4_G32) {
        const uint8_t* dp = data + elem_off / 2u;
        const uint8_t* sp = scales_f16 + grp_off * 2u;
        for (size_t g = 0u; g < n_groups; ++g) {
            float scale = 0.0f;
            if (!f16_to_f32_finite_inline(read_u16_le(sp + g * 2u), scale)) {
                err = "mongrelkv: non-finite FP16 scale in MKKV int4_g32";
                return false;
            }
            const uint8_t* gd = dp + g * 16u;
            float* dst = out + g * 32u;
            for (size_t b = 0u; b < 16u; ++b) {
                const uint8_t packed = gd[b];
                const int lo = static_cast<int>(packed & 0x0Fu) - ((packed & 0x08u) ? 16 : 0);
                const int hi = static_cast<int>(packed >> 4u) - ((packed & 0x80u) ? 16 : 0);
                const float v0 = static_cast<float>(lo) * scale;
                const float v1 = static_cast<float>(hi) * scale;
                if (!std::isfinite(v0) || !std::isfinite(v1)) {
                    err = "mongrelkv: non-finite dequantized int4_g32 value";
                    return false;
                }
                dst[b * 2u] = v0;
                dst[b * 2u + 1u] = v1;
            }
        }
        return true;
    }
    err = "mongrelkv: unsupported MKKV wire quant";
    return false;
}

// Direct wire -> packed Gemma 4 head without intermediate FP32 full-layer buffers (or optional L1 stack buffer).
inline bool pack_mkkv_wire_head_direct(const uint8_t* data, const uint8_t* scales_f16, mk_mkkv_quant_t quant,
                                       size_t head_vec_idx, int hd, Gemma4KvPacking fmt, bool apply_hadamard256,
                                       uint8_t* dst, std::string& err) {
    // Fast direct BF16 -> F16 or BF16 -> F8 without touching a float[512] stack buffer.
    if (quant == MK_MKKV_QUANT_BF16 && fmt == Gemma4KvPacking::F16) {
        const uint8_t* p = data + head_vec_idx * static_cast<size_t>(hd) * 2u;
        if (!bf16_to_f16_finite_row(p, hd, reinterpret_cast<uint16_t*>(dst))) {
            err = "mongrelkv: non-finite or overflowing BF16->F16 element in MKKV wire";
            return false;
        }
        return true;
    }
    if (quant == MK_MKKV_QUANT_BF16 && fmt == Gemma4KvPacking::F8) {
        const uint8_t* p = data + head_vec_idx * static_cast<size_t>(hd) * 2u;
        for (int i = 0; i < hd; ++i) {
            const uint16_t b = read_u16_le(p + static_cast<size_t>(i) * 2u);
            if ((b & 0x7F80u) == 0x7F80u) {
                err = "mongrelkv: non-finite BF16 element in MKKV wire";
                return false;
            }
            const uint32_t u = static_cast<uint32_t>(b) << 16u;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            if (!f32_to_e4m3_finite_checked(f, dst[i])) {
                err = "mongrelkv: non-finite BF16->F8 element in MKKV wire";
                return false;
            }
        }
        return true;
    }
    float buf[512];
    if (!decode_mkkv_wire_head_to_f32(data, scales_f16, quant, head_vec_idx, hd, buf, err)) return false;
    if (fmt == Gemma4KvPacking::F4) {
        return pack_f32_head_already_finite_f4(buf, hd, apply_hadamard256, dst);
    }
    return pack_f32_head_inline(buf, hd, fmt, apply_hadamard256, dst, err);
}

struct PrecomputedRope {
    bool active = false;
    mk_rope_style_t style = MK_ROPE_PROPORTIONAL;
    size_t head_dim = 0u;
    size_t rope_dim = 0u;
    size_t pairs = 0u;
    std::vector<double> cos_tbl;
    std::vector<double> sin_tbl;
};

bool build_precomputed_rope(const Gemma4RopeRebaseConfig* cfg, size_t head_dim, PrecomputedRope& out,
                            std::string& err) {
    out = {};
    if (!cfg || cfg->delta_pos == 0 || cfg->style == MK_ROPE_NONE || cfg->rope_dim == 0u) return true;
    if (head_dim == 0u || (head_dim % 2u) != 0u || cfg->rope_dim > head_dim || (cfg->rope_dim % 2u) != 0u ||
        !std::isfinite(cfg->rope_base) || cfg->rope_base <= 0.0 ||
        !std::isfinite(cfg->freq_scale) || cfg->freq_scale <= 0.0) {
        err = "mongrelkv: invalid RoPE rebase parameters";
        return false;
    }
    if (cfg->delta_pos > MK_ROPE_MAX_DELTA_POS || cfg->delta_pos < -MK_ROPE_MAX_DELTA_POS) {
        err = "mongrelkv: RoPE delta_pos exceeds FP64 exact integer range";
        return false;
    }
    const double dp = static_cast<double>(cfg->delta_pos) * cfg->freq_scale;
    if (!std::isfinite(dp)) {
        err = "mongrelkv: non-finite RoPE delta_pos * freq_scale";
        return false;
    }
    const size_t pairs = cfg->rope_dim / 2u;
    const double denom = (cfg->style == MK_ROPE_PROPORTIONAL) ? static_cast<double>(head_dim)
                                                              : static_cast<double>(cfg->rope_dim);
    out.active = true;
    out.style = cfg->style;
    out.head_dim = head_dim;
    out.rope_dim = cfg->rope_dim;
    out.pairs = pairs;
    out.cos_tbl.resize(pairs);
    out.sin_tbl.resize(pairs);
    for (size_t j = 0u; j < pairs; ++j) {
        const double exponent = -(2.0 * static_cast<double>(j)) / denom;
        const double theta = dp * std::pow(cfg->rope_base, exponent);
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        if (!std::isfinite(theta) || !std::isfinite(c) || !std::isfinite(s)) {
            err = "mongrelkv: non-finite RoPE angle";
            return false;
        }
        out.cos_tbl[j] = c;
        out.sin_tbl[j] = s;
    }
    return true;
}

inline bool apply_rope_head_f64_inplace(float* vec, const PrecomputedRope& rope, std::string& err) {
    const double flt_max = static_cast<double>(std::numeric_limits<float>::max());
    const size_t half_hd = rope.head_dim / 2u;
    const size_t half_rd = rope.rope_dim / 2u;
    for (size_t j = 0u; j < rope.pairs; ++j) {
        size_t i0 = 0u, i1 = 0u;
        if (rope.style == MK_ROPE_PROPORTIONAL) {
            i0 = j;
            i1 = j + half_hd;
        } else if (rope.style == MK_ROPE_NEOX) {
            i0 = j;
            i1 = j + half_rd;
        } else {
            i0 = 2u * j;
            i1 = 2u * j + 1u;
        }
        const double x0 = static_cast<double>(vec[i0]);
        const double x1 = static_cast<double>(vec[i1]);
        const double y0 = x0 * rope.cos_tbl[j] - x1 * rope.sin_tbl[j];
        const double y1 = x0 * rope.sin_tbl[j] + x1 * rope.cos_tbl[j];
        if (!std::isfinite(y0) || std::fabs(y0) > flt_max || !std::isfinite(y1) || std::fabs(y1) > flt_max) {
            err = "mongrelkv: RoPE rotation overflowed finite FP32 range";
            return false;
        }
        vec[i0] = static_cast<float>(y0);
        vec[i1] = static_cast<float>(y1);
    }
    return true;
}

inline size_t gemma4_pack_row_bytes(int hd, Gemma4KvPacking fmt) {
    return fmt == Gemma4KvPacking::F4 ? static_cast<size_t>(hd / 2 + hd / 16)
                                      : (fmt == Gemma4KvPacking::F8 ? static_cast<size_t>(hd)
                                                                    : static_cast<size_t>(hd) * 2u);
}

inline bool decode_hybrid_kv_row_to_f32(const uint8_t* wire, uint8_t wire_kv_type, size_t row_idx, int64_t hd,
                                        float* out, std::string& err) {
    if (wire_kv_type == MK_HYBRID_KV_F16) {
        const uint8_t* p = wire + row_idx * static_cast<size_t>(hd) * 2u;
        for (int64_t d = 0; d < hd; ++d) {
            if (!f16_to_f32_finite_inline(read_u16_le(p + static_cast<size_t>(d) * 2u), out[d])) {
                err = "mongrelkv: non-finite FP16 value in MHSP QSA KV";
                return false;
            }
        }
        return true;
    }
    if (wire_kv_type == MK_HYBRID_KV_Q8_0) {
        const size_t blocks_per_row = static_cast<size_t>(hd) / 32u;
        const uint8_t* p = wire + row_idx * blocks_per_row * 34u;
        for (size_t b = 0u; b < blocks_per_row; ++b) {
            float scale = 0.0f;
            if (!f16_to_f32_finite_inline(read_u16_le(p + b * 34u), scale)) {
                err = "mongrelkv: non-finite FP16 scale in MHSP Q8_0 KV";
                return false;
            }
            const uint8_t* qs = p + b * 34u + 2u;
            float* dst = out + b * 32u;
            for (size_t j = 0u; j < 32u; ++j) {
                const float v = static_cast<float>(u8_to_i8(qs[j])) * scale;
                if (!std::isfinite(v)) {
                    err = "mongrelkv: non-finite dequantized MHSP Q8_0 KV element";
                    return false;
                }
                dst[j] = v;
            }
        }
        return true;
    }
    err = "mongrelkv: unsupported MHSP wire KV type";
    return false;
}

inline bool quant_qsa_row_q8(const float* src, int64_t hd, int64_t q8_group, int8_t* dq, uint16_t* ds) {
    const int64_t ng = hd / q8_group;
    for (int64_t grp = 0; grp < ng; ++grp) {
        const float* x = src + grp * q8_group;
        float amax = 0.0f;
        for (int64_t i = 0; i < q8_group; ++i) {
            if (!std::isfinite(x[i])) return false;
            amax = std::max(amax, std::fabs(x[i]));
        }
        const float raw_s = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        uint16_t sb = 0u;
        if (!f32_to_f16_finite_scalar(raw_s, sb)) return false;
        float seff = 0.0f;
        if (!f16_to_f32_finite_inline(sb, seff)) return false;
        if (amax > 0.0f && seff == 0.0f) {
            sb = 0x0001u;
            (void) f16_to_f32_finite_inline(sb, seff);
        }
        ds[grp] = sb;
        int8_t* out_q = dq + grp * q8_group;
        for (int64_t i = 0; i < q8_group; ++i) {
            int q = seff > 0.0f ? static_cast<int>(std::nearbyintf(x[i] / seff)) : 0;
            q = std::clamp(q, -127, 127);
            out_q[i] = static_cast<int8_t>(q);
        }
    }
    return true;
}

}  // namespace

bool mongrelkv_pack_gemma4_head(const float* src, int hd, Gemma4KvPacking fmt, bool apply_hadamard256,
                                uint8_t* dst, std::string& err) {
    if (!src || !dst || (hd != 256 && hd != 512)) {
        err = "mongrelkv: invalid Gemma 4 KV head dimensions";
        return false;
    }
    return pack_f32_head_inline(src, hd, fmt, apply_hadamard256, dst, err);
}

bool mongrelkv_pack_gemma4_mkkv_layers(const StagedMkkvPage& page, Gemma4KvPacking fmt,
                                       const Gemma4RopeRebaseConfig* rope_cfg,
                                       const Gemma4PackedLayerDst* dsts, size_t n_dsts, std::string& err) {
    if (n_dsts == 0u) return true;
    if (!dsts || page.n_tokens == 0u || page.n_kv_heads == 0u) {
        err = "mongrelkv: invalid Gemma 4 MKKV pack arguments";
        return false;
    }
    const size_t n_tok = static_cast<size_t>(page.n_tokens);
    const size_t n_kv = static_cast<size_t>(page.n_kv_heads);
    const size_t wire_sz = page.raw_wire.size();

    std::vector<PrecomputedRope> ropes(n_dsts);
    struct Task {
        size_t dst_idx;
        size_t tok_begin;
        size_t tok_end;
    };
    constexpr size_t kTokChunk = 256u;
    std::vector<Task> tasks;
    tasks.reserve(n_dsts * ((n_tok + kTokChunk - 1u) / kTokChunk));

    for (size_t di = 0u; di < n_dsts; ++di) {
        const Gemma4PackedLayerDst& d = dsts[di];
        if (d.layer_idx >= page.layers.size() || !d.k_out || !d.v_out) {
            err = "mongrelkv: invalid Gemma 4 packed layer destination";
            return false;
        }
        const StagedMkkvLayer& lv = page.layers[d.layer_idx];
        if (lv.head_dim != 256u && lv.head_dim != 512u) {
            err = "mongrelkv: invalid Gemma 4 KV head dimensions";
            return false;
        }
        const size_t elems = n_tok * n_kv * static_cast<size_t>(lv.head_dim);
        const bool use_wire = lv.has_wire() && !page.raw_wire.empty();
        if (use_wire) {
            if (lv.k_data_off > wire_sz || lv.k_data_len > wire_sz - lv.k_data_off ||
                lv.v_data_off > wire_sz || lv.v_data_len > wire_sz - lv.v_data_off ||
                lv.k_scales_off > wire_sz || lv.k_scales_len > wire_sz - lv.k_scales_off ||
                lv.v_scales_off > wire_sz || lv.v_scales_len > wire_sz - lv.v_scales_off) {
                err = "mongrelkv: MKKV layer wire span out of bounds";
                return false;
            }
        } else if (lv.k_f32.size() != elems || lv.v_f32.size() != elems) {
            err = "mongrelkv: MKKV layer missing both wire bytes and FP32 tensors";
            return false;
        }
        if (rope_cfg && rope_cfg->delta_pos != 0) {
            if (!lv.is_global) {
                err = "mongrelkv: non-zero RoPE delta_pos is forbidden on local SWA layer";
                return false;
            }
            if (!build_precomputed_rope(rope_cfg, lv.head_dim, ropes[di], err)) return false;
        }
        for (size_t t0 = 0u; t0 < n_tok; t0 += kTokChunk) {
            tasks.push_back({di, t0, std::min(t0 + kTokChunk, n_tok)});
        }
    }

    return mongrelkv_parallel_for(
        tasks.size(), 0u,
        [&](size_t ti, std::string& lerr) -> bool {
            const Task& task = tasks[ti];
            const Gemma4PackedLayerDst& dst = dsts[task.dst_idx];
            const StagedMkkvLayer& lv = page.layers[dst.layer_idx];
            const PrecomputedRope& rope = ropes[task.dst_idx];
            const int hd = static_cast<int>(lv.head_dim);
            const size_t rb = gemma4_pack_row_bytes(hd, fmt);
            const size_t cell_b = n_kv * rb;
            const bool use_wire = lv.has_wire() && !page.raw_wire.empty();
            const uint8_t* wire = page.raw_wire.data();
            const uint8_t* k_wire = use_wire ? (wire + lv.k_data_off) : nullptr;
            const uint8_t* v_wire = use_wire ? (wire + lv.v_data_off) : nullptr;
            const uint8_t* ks_wire = (use_wire && lv.k_scales_len > 0u) ? (wire + lv.k_scales_off) : nullptr;
            const uint8_t* vs_wire = (use_wire && lv.v_scales_len > 0u) ? (wire + lv.v_scales_off) : nullptr;

            float k_buf[512];
            for (size_t t = task.tok_begin; t < task.tok_end; ++t) {
                for (size_t h = 0u; h < n_kv; ++h) {
                    const size_t vec_idx = t * n_kv + h;
                    const size_t dst_off = t * cell_b + h * rb;
                    if (use_wire) {
                        if (rope.active) {
                            if (!decode_mkkv_wire_head_to_f32(k_wire, ks_wire, lv.quant, vec_idx, hd, k_buf, lerr) ||
                                !apply_rope_head_f64_inplace(k_buf, rope, lerr)) {
                                return false;
                            }
                            if (fmt == Gemma4KvPacking::F4) {
                                pack_f32_head_already_finite_f4(k_buf, hd, dst.apply_hadamard256_k, dst.k_out + dst_off);
                            } else if (!pack_f32_head_inline(k_buf, hd, fmt, dst.apply_hadamard256_k,
                                                             dst.k_out + dst_off, lerr)) {
                                return false;
                            }
                        } else {
                            if (!pack_mkkv_wire_head_direct(k_wire, ks_wire, lv.quant, vec_idx, hd, fmt,
                                                            dst.apply_hadamard256_k, dst.k_out + dst_off, lerr)) {
                                return false;
                            }
                        }
                        if (!pack_mkkv_wire_head_direct(v_wire, vs_wire, lv.quant, vec_idx, hd, fmt, false,
                                                        dst.v_out + dst_off, lerr)) {
                            return false;
                        }
                    } else {
                        const size_t src_off = vec_idx * static_cast<size_t>(hd);
                        if (rope.active) {
                            for (int i = 0; i < hd; ++i) {
                                const float val = lv.k_f32[src_off + static_cast<size_t>(i)];
                                if (!std::isfinite(val)) {
                                    lerr = "mongrelkv: non-finite K element before RoPE rebase";
                                    return false;
                                }
                                k_buf[i] = val;
                            }
                            if (!apply_rope_head_f64_inplace(k_buf, rope, lerr)) return false;
                            if (fmt == Gemma4KvPacking::F4) {
                                pack_f32_head_already_finite_f4(k_buf, hd, dst.apply_hadamard256_k, dst.k_out + dst_off);
                            } else if (!pack_f32_head_inline(k_buf, hd, fmt, dst.apply_hadamard256_k,
                                                             dst.k_out + dst_off, lerr)) {
                                return false;
                            }
                        } else {
                            if (!pack_f32_head_inline(lv.k_f32.data() + src_off, hd, fmt, dst.apply_hadamard256_k,
                                                      dst.k_out + dst_off, lerr)) {
                                return false;
                            }
                        }
                        if (!pack_f32_head_inline(lv.v_f32.data() + src_off, hd, fmt, false,
                                                  dst.v_out + dst_off, lerr)) {
                            return false;
                        }
                    }
                }
            }
            return true;
        },
        err);
}

bool mongrelkv_pack_gemma4_mkkv_layer(const StagedMkkvPage& page, size_t layer_idx, Gemma4KvPacking fmt,
                                      bool apply_hadamard256_k, const Gemma4RopeRebaseConfig* rope_cfg,
                                      uint8_t* k_out, uint8_t* v_out, std::string& err) {
    const Gemma4PackedLayerDst dst{layer_idx, apply_hadamard256_k, k_out, v_out};
    return mongrelkv_pack_gemma4_mkkv_layers(page, fmt, rope_cfg, &dst, 1u, err);
}

bool mongrelkv_scatter_qsa_f16_paged(const uint8_t* k_wire, size_t k_wire_len,
                                     const uint8_t* v_wire, size_t v_wire_len,
                                     int64_t n_pos, int64_t nh, int64_t hd, int64_t page_size,
                                     uint16_t* k_paged, uint16_t* v_paged, std::string& err) {
    if (!k_wire || !v_wire || !k_paged || !v_paged || n_pos <= 0 || nh <= 0 || hd <= 0 || page_size <= 0) {
        err = "mongrelkv: invalid QSA F16 paged scatter arguments";
        return false;
    }
    const size_t total_wire_bytes = static_cast<size_t>(n_pos) * static_cast<size_t>(nh) *
                                    static_cast<size_t>(hd) * sizeof(uint16_t);
    if (k_wire_len != total_wire_bytes || v_wire_len != total_wire_bytes) {
        err = "mongrelkv: QSA F16 wire byte length mismatch";
        return false;
    }
    const size_t n_pages = static_cast<size_t>((n_pos + page_size - 1) / page_size);
    const size_t work_elems = static_cast<size_t>(n_pos) * static_cast<size_t>(nh) * static_cast<size_t>(hd);
    const size_t max_thr = work_elems >= 65536u ? 0u : 1u;

    return mongrelkv_parallel_for(
        n_pages, max_thr,
        [&](size_t pg, std::string& lerr) -> bool {
            const int64_t t0 = static_cast<int64_t>(pg) * page_size;
            const int64_t t_end = std::min<int64_t>(t0 + page_size, n_pos);
            for (int64_t t = t0; t < t_end; ++t) {
                const int64_t in_pg = t - t0;
                for (int64_t h = 0; h < nh; ++h) {
                    const size_t src_byte_off =
                        (static_cast<size_t>(t) * static_cast<size_t>(nh) + static_cast<size_t>(h)) *
                        static_cast<size_t>(hd) * 2u;
                    const size_t dst_off =
                        ((pg * static_cast<size_t>(nh) + static_cast<size_t>(h)) * static_cast<size_t>(page_size) +
                         static_cast<size_t>(in_pg)) *
                        static_cast<size_t>(hd);
                    const uint8_t* sk = k_wire + src_byte_off;
                    const uint8_t* sv = v_wire + src_byte_off;
                    uint16_t* dk = k_paged + dst_off;
                    uint16_t* dv = v_paged + dst_off;
                    uint32_t bad = 0u;
                    for (int64_t d = 0; d < hd; ++d) {
                        const uint16_t kb = read_u16_le(sk + static_cast<size_t>(d) * 2u);
                        const uint16_t vb = read_u16_le(sv + static_cast<size_t>(d) * 2u);
                        bad |= static_cast<uint32_t>((kb & 0x7C00u) == 0x7C00u) |
                               static_cast<uint32_t>((vb & 0x7C00u) == 0x7C00u);
                        dk[d] = kb;
                        dv[d] = vb;
                    }
                    if (bad != 0u) {
                        lerr = "mongrelkv: non-finite FP16 value in MHSP QSA KV";
                        return false;
                    }
                }
            }
            // Zero only unused trailing slots of a partial final page.
            const int64_t rem = (t0 + page_size) - t_end;
            if (rem > 0) {
                const int64_t in_pg0 = t_end - t0;
                const size_t zero_bytes = static_cast<size_t>(rem) * static_cast<size_t>(hd) * sizeof(uint16_t);
                for (int64_t h = 0; h < nh; ++h) {
                    const size_t dst_off =
                        ((pg * static_cast<size_t>(nh) + static_cast<size_t>(h)) * static_cast<size_t>(page_size) +
                         static_cast<size_t>(in_pg0)) *
                        static_cast<size_t>(hd);
                    std::memset(k_paged + dst_off, 0, zero_bytes);
                    std::memset(v_paged + dst_off, 0, zero_bytes);
                }
            }
            return true;
        },
        err);
}

bool mongrelkv_pack_qsa_kv_from_wire(const uint8_t* k_wire, size_t k_wire_len,
                                     const uint8_t* v_wire, size_t v_wire_len,
                                     uint8_t wire_kv_type, bool dst_int8,
                                     int64_t n_pos, int64_t nh, int64_t hd, int64_t page_size, int64_t q8_group,
                                     uint8_t* k_out, uint8_t* v_out, uint16_t* ks_out, uint16_t* vs_out,
                                     std::string& err) {
    if (!k_wire || !v_wire || !k_out || !v_out || n_pos <= 0 || nh <= 0 || hd <= 0 || page_size <= 0) {
        err = "mongrelkv: invalid QSA wire pack arguments";
        return false;
    }
    if (wire_kv_type == MK_HYBRID_KV_F16 && !dst_int8) {
        return mongrelkv_scatter_qsa_f16_paged(k_wire, k_wire_len, v_wire, v_wire_len, n_pos, nh, hd, page_size,
                                               reinterpret_cast<uint16_t*>(k_out), reinterpret_cast<uint16_t*>(v_out),
                                               err);
    }
    size_t exp_wire = 0u;
    const uint64_t n_elems = static_cast<uint64_t>(n_pos) * static_cast<uint64_t>(nh) * static_cast<uint64_t>(hd);
    if (wire_kv_type == MK_HYBRID_KV_F16) {
        exp_wire = static_cast<size_t>(n_elems * 2u);
    } else if (wire_kv_type == MK_HYBRID_KV_Q8_0) {
        if ((hd % 32) != 0) {
            err = "mongrelkv: MHSP Q8_0 head_dim must be divisible by 32";
            return false;
        }
        exp_wire = static_cast<size_t>((n_elems / 32u) * 34u);
    } else {
        err = "mongrelkv: unsupported MHSP wire KV type";
        return false;
    }
    if (k_wire_len != exp_wire || v_wire_len != exp_wire) {
        err = "mongrelkv: MHSP QSA KV wire byte length mismatch";
        return false;
    }
    if (dst_int8) {
        if (q8_group <= 0 || (hd % q8_group) != 0 || !ks_out || !vs_out) {
            err = "mongrelkv: QSA head_dim not divisible by KV_Q8_GROUP or missing scale buffers";
            return false;
        }
    }
    const size_t n_pages = static_cast<size_t>((n_pos + page_size - 1) / page_size);
    const size_t work_elems = static_cast<size_t>(n_pos) * static_cast<size_t>(nh) * static_cast<size_t>(hd);
    const size_t max_thr = work_elems >= 65536u ? 0u : 1u;
    const int64_t ng = dst_int8 ? (hd / q8_group) : 0;

    return mongrelkv_parallel_for(
        n_pages, max_thr,
        [&](size_t pg, std::string& lerr) -> bool {
            std::vector<float> row_k(static_cast<size_t>(hd));
            std::vector<float> row_v(static_cast<size_t>(hd));
            const int64_t t0 = static_cast<int64_t>(pg) * page_size;
            const int64_t t_end = std::min<int64_t>(t0 + page_size, n_pos);
            for (int64_t t = t0; t < t_end; ++t) {
                const int64_t in_pg = t - t0;
                for (int64_t h = 0; h < nh; ++h) {
                    const size_t row_idx = static_cast<size_t>(t) * static_cast<size_t>(nh) + static_cast<size_t>(h);
                    const size_t base_cell =
                        (pg * static_cast<size_t>(nh) + static_cast<size_t>(h)) * static_cast<size_t>(page_size) +
                        static_cast<size_t>(in_pg);
                    if (!decode_hybrid_kv_row_to_f32(k_wire, wire_kv_type, row_idx, hd, row_k.data(), lerr) ||
                        !decode_hybrid_kv_row_to_f32(v_wire, wire_kv_type, row_idx, hd, row_v.data(), lerr)) {
                        return false;
                    }
                    if (!dst_int8) {
                        auto* k16 = reinterpret_cast<uint16_t*>(k_out) + base_cell * static_cast<size_t>(hd);
                        auto* v16 = reinterpret_cast<uint16_t*>(v_out) + base_cell * static_cast<size_t>(hd);
                        if (!f32_to_f16_finite_row(row_k.data(), static_cast<int>(hd), k16) ||
                            !f32_to_f16_finite_row(row_v.data(), static_cast<int>(hd), v16)) {
                            lerr = "mongrelkv: non-finite or overflowing FP16 value in MHSP QSA KV";
                            return false;
                        }
                    } else {
                        auto* kq = reinterpret_cast<int8_t*>(k_out) + base_cell * static_cast<size_t>(hd);
                        auto* vq = reinterpret_cast<int8_t*>(v_out) + base_cell * static_cast<size_t>(hd);
                        uint16_t* ks = ks_out + base_cell * static_cast<size_t>(ng);
                        uint16_t* vs = vs_out + base_cell * static_cast<size_t>(ng);
                        if (!quant_qsa_row_q8(row_k.data(), hd, q8_group, kq, ks) ||
                            !quant_qsa_row_q8(row_v.data(), hd, q8_group, vq, vs)) {
                            lerr = "mongrelkv: non-finite value quantizing MHSP QSA KV to int8";
                            return false;
                        }
                    }
                }
            }
            // Zero trailing partial-page slots [t_end, t0 + page_size).
            const int64_t rem = (t0 + page_size) - t_end;
            if (rem > 0) {
                const int64_t in_pg0 = t_end - t0;
                for (int64_t h = 0; h < nh; ++h) {
                    const size_t base_cell =
                        (pg * static_cast<size_t>(nh) + static_cast<size_t>(h)) * static_cast<size_t>(page_size) +
                        static_cast<size_t>(in_pg0);
                    if (!dst_int8) {
                        const size_t zbytes = static_cast<size_t>(rem) * static_cast<size_t>(hd) * sizeof(uint16_t);
                        std::memset(reinterpret_cast<uint16_t*>(k_out) + base_cell * static_cast<size_t>(hd), 0, zbytes);
                        std::memset(reinterpret_cast<uint16_t*>(v_out) + base_cell * static_cast<size_t>(hd), 0, zbytes);
                    } else {
                        const size_t qbytes = static_cast<size_t>(rem) * static_cast<size_t>(hd);
                        const size_t sbytes = static_cast<size_t>(rem) * static_cast<size_t>(ng) * sizeof(uint16_t);
                        std::memset(k_out + base_cell * static_cast<size_t>(hd), 0, qbytes);
                        std::memset(v_out + base_cell * static_cast<size_t>(hd), 0, qbytes);
                        std::memset(ks_out + base_cell * static_cast<size_t>(ng), 0, sbytes);
                        std::memset(vs_out + base_cell * static_cast<size_t>(ng), 0, sbytes);
                    }
                }
            }
            return true;
        },
        err);
}

bool mongrelkv_mhsp_gdn_state_to_basalt(const float* src_nv_dv_dk, size_t nk, size_t nv, size_t dv, size_t dk,
                                        float* dst_dk_nv_dv, std::string& err) {
    if (!src_nv_dv_dk || !dst_dk_nv_dv || nk == 0u || nv == 0u || dv == 0u || dk == 0u || (nv % nk) != 0u) {
        err = "mongrelkv: invalid GDN state dimensions for HF->GGUF [NV,DV,DK]->[DK,NV,DV] conversion";
        return false;
    }
    const size_t rep = nv / nk;
    const size_t total = nv * dv * dk;
    const size_t max_thr = total >= (256u * 1024u) ? 0u : 1u;
    constexpr size_t kTile = 16u;

    return mongrelkv_parallel_for(
        nv, max_thr,
        [&](size_t hf_h, std::string& lerr) -> bool {
            const size_t qh = hf_h / rep;
            const size_t r = hf_h % rep;
            const size_t gguf_h = r * nk + qh;
            const float* head_src = src_nv_dv_dk + hf_h * dv * dk;
            // Two-stage L1-resident tile transpose: contiguous reads along i, contiguous writes along j.
            alignas(64) float tile[kTile][kTile];
            for (size_t j0 = 0u; j0 < dv; j0 += kTile) {
                const size_t jn = std::min(kTile, dv - j0);
                for (size_t i0 = 0u; i0 < dk; i0 += kTile) {
                    const size_t in = std::min(kTile, dk - i0);
                    for (size_t dj = 0u; dj < jn; ++dj) {
                        const float* srow = head_src + (j0 + dj) * dk + i0;
                        for (size_t di = 0u; di < in; ++di) {
                            const float v = srow[di];
                            if (!std::isfinite(v)) {
                                lerr = "mongrelkv: non-finite GDN state element";
                                return false;
                            }
                            tile[di][dj] = v;
                        }
                    }
                    for (size_t di = 0u; di < in; ++di) {
                        float* drow = dst_dk_nv_dv + ((i0 + di) * nv + gguf_h) * dv + j0;
                        std::memcpy(drow, tile[di], jn * sizeof(float));
                    }
                }
            }
            return true;
        },
        err);
}

bool mongrelkv_basalt_gdn_state_to_canonical(const float* src_dk_nv_dv, size_t nk, size_t nv, size_t dv, size_t dk,
                                             float* dst_nv_dv_dk, std::string& err) {
    if (!src_dk_nv_dv || !dst_nv_dv_dk || nk == 0u || nv == 0u || dv == 0u || dk == 0u || (nv % nk) != 0u) {
        err = "mongrelkv: invalid GDN state dimensions for GGUF->HF [DK,NV,DV]->[NV,DV,DK] conversion";
        return false;
    }
    const size_t rep = nv / nk;
    const size_t total = nv * dv * dk;
    const size_t max_thr = total >= (256u * 1024u) ? 0u : 1u;
    constexpr size_t kTile = 16u;

    return mongrelkv_parallel_for(
        nv, max_thr,
        [&](size_t hf_h, std::string& lerr) -> bool {
            const size_t qh = hf_h / rep;
            const size_t r = hf_h % rep;
            const size_t gguf_h = r * nk + qh;
            float* head_dst = dst_nv_dv_dk + hf_h * dv * dk;
            alignas(64) float tile[kTile][kTile];
            for (size_t i0 = 0u; i0 < dk; i0 += kTile) {
                const size_t in = std::min(kTile, dk - i0);
                for (size_t j0 = 0u; j0 < dv; j0 += kTile) {
                    const size_t jn = std::min(kTile, dv - j0);
                    for (size_t di = 0u; di < in; ++di) {
                        const float* srow = src_dk_nv_dv + ((i0 + di) * nv + gguf_h) * dv + j0;
                        for (size_t dj = 0u; dj < jn; ++dj) {
                            const float v = srow[dj];
                            if (!std::isfinite(v)) {
                                lerr = "mongrelkv: non-finite GDN state element";
                                return false;
                            }
                            tile[dj][di] = v;
                        }
                    }
                    for (size_t dj = 0u; dj < jn; ++dj) {
                        std::memcpy(head_dst + (j0 + dj) * dk + i0, tile[dj], in * sizeof(float));
                    }
                }
            }
            return true;
        },
        err);
}

bool mongrelkv_mhsp_gdn_conv_to_basalt(const float* src_taps_ch, size_t dconv_m1, size_t nk, size_t dk,
                                       size_t nv, size_t dv, float* dst_ch_taps, std::string& err) {
    if (!src_taps_ch || !dst_ch_taps || dconv_m1 == 0u || nk == 0u || dk == 0u || nv == 0u || dv == 0u ||
        (nv % nk) != 0u) {
        err = "mongrelkv: invalid GDN conv_state dimensions for HF->GGUF [dconv-1,C]->[C,dconv-1] conversion";
        return false;
    }
    const size_t qk_dim = 2u * nk * dk;
    const size_t v_dim = nv * dv;
    const size_t c_total = qk_dim + v_dim;
    const size_t rep = nv / nk;
    const size_t total = dconv_m1 * c_total;

    auto run_qk = [&](size_t c0, size_t c1, std::string& lerr) -> bool {
        for (size_t c = c0; c < c1; ++c) {
            float* drow = dst_ch_taps + c * dconv_m1;
            for (size_t tap = 0u; tap < dconv_m1; ++tap) {
                const float val = src_taps_ch[tap * c_total + c];
                if (!std::isfinite(val)) {
                    lerr = "mongrelkv: non-finite GDN conv_state Q/K element";
                    return false;
                }
                drow[tap] = val;
            }
        }
        return true;
    };

    auto run_v_head = [&](size_t hf_h, std::string& lerr) -> bool {
        const size_t qh = hf_h / rep;
        const size_t r = hf_h % rep;
        const size_t gguf_h = r * nk + qh;
        const size_t src_base = qk_dim + hf_h * dv;
        const size_t dst_base = qk_dim + gguf_h * dv;
        for (size_t d = 0u; d < dv; ++d) {
            float* drow = dst_ch_taps + (dst_base + d) * dconv_m1;
            for (size_t tap = 0u; tap < dconv_m1; ++tap) {
                const float val = src_taps_ch[tap * c_total + src_base + d];
                if (!std::isfinite(val)) {
                    lerr = "mongrelkv: non-finite GDN conv_state V element";
                    return false;
                }
                drow[tap] = val;
            }
        }
        return true;
    };

    if (total < (1024u * 1024u)) {
        if (!run_qk(0u, qk_dim, err)) return false;
        for (size_t hf_h = 0u; hf_h < nv; ++hf_h) {
            if (!run_v_head(hf_h, err)) return false;
        }
        return true;
    }

    constexpr size_t kQkChunk = 1024u;
    const size_t n_qk_chunks = (qk_dim + kQkChunk - 1u) / kQkChunk;
    return mongrelkv_parallel_for(
        n_qk_chunks + nv, 0u,
        [&](size_t task_idx, std::string& lerr) -> bool {
            if (task_idx < n_qk_chunks) {
                const size_t c0 = task_idx * kQkChunk;
                return run_qk(c0, std::min(c0 + kQkChunk, qk_dim), lerr);
            }
            return run_v_head(task_idx - n_qk_chunks, lerr);
        },
        err);
}

bool mongrelkv_mhsp_gdn_conv_shard_tp(const float* src, size_t dconv_m1, size_t nk, size_t dk, size_t nv, size_t dv,
                                      size_t tp_rank, size_t tp_size, std::vector<float>& dst, std::string& err) {
    if (!src || dconv_m1 == 0u || nk == 0u || dk == 0u || nv == 0u || dv == 0u ||
        tp_size == 0u || tp_rank >= tp_size || (nk % tp_size) != 0u || (nv % tp_size) != 0u) {
        err = "mongrelkv: invalid GDN conv_state TP sharding dimensions";
        return false;
    }
    const size_t q_total = nk * dk;
    const size_t k_total = nk * dk;
    const size_t v_total = nv * dv;
    const size_t c_total = q_total + k_total + v_total;
    const size_t q_shard = q_total / tp_size;
    const size_t k_shard = k_total / tp_size;
    const size_t v_shard = v_total / tp_size;
    const size_t c_shard = q_shard + k_shard + v_shard;
    dst.resize(dconv_m1 * c_shard);
    for (size_t r = 0u; r < dconv_m1; ++r) {
        const float* srow = src + r * c_total;
        float* drow = dst.data() + r * c_shard;
        std::memcpy(drow, srow + tp_rank * q_shard, q_shard * sizeof(float));
        std::memcpy(drow + q_shard, srow + q_total + tp_rank * k_shard, k_shard * sizeof(float));
        std::memcpy(drow + q_shard + k_shard, srow + q_total + k_total + tp_rank * v_shard, v_shard * sizeof(float));
    }
    return true;
}

bool mongrelkv_mhsp_ple_conv_to_basalt(const float* src, size_t rows, size_t channels, float* dst, std::string& err) {
    if (!src || !dst || rows == 0u || channels == 0u) {
        err = "mongrelkv: invalid PLE conv dimensions";
        return false;
    }
    const size_t total = rows * channels;
    constexpr size_t kChChunk = 16384u;
    const size_t n_chunks = (channels + kChChunk - 1u) / kChChunk;
    const size_t max_thr = total >= (2u * 1024u * 1024u) ? 0u : 1u;

    return mongrelkv_parallel_for(
        n_chunks, max_thr,
        [&](size_t ci, std::string& lerr) -> bool {
            const size_t c0 = ci * kChChunk;
            const size_t c1 = std::min(c0 + kChChunk, channels);
            for (size_t c = c0; c < c1; ++c) {
                float* dcol = dst + rows * c;
                for (size_t r = 0u; r < rows; ++r) {
                    const float v = src[r * channels + c];
                    if (!std::isfinite(v)) {
                        lerr = "mongrelkv: non-finite PLE conv element";
                        return false;
                    }
                    dcol[r] = v;
                }
            }
            return true;
        },
        err);
}

bool mongrelkv_resolve_qsa_idx_dead(int64_t n_pos, size_t idx_hd, size_t n_rot, float eps, float mscale,
                                    const float* ring, size_t ring_elems, const float* pooled, size_t pooled_elems,
                                    const float* w_k_norm, float* dead_out, std::string& err) {
    if (!dead_out || idx_hd == 0u || n_rot > idx_hd || n_pos <= 0 || !std::isfinite(mscale)) {
        err = "mongrelkv: invalid QSA idx_dead parameters";
        return false;
    }
    if (n_pos < static_cast<int64_t>(MK_MHSP_INDEXER_RING_ENTRIES)) {
        if (!ring || ring_elems < idx_hd || !w_k_norm) {
            err = "mongrelkv: missing raw indexer_ring[0] or indexer.k_norm.weight for n_pos < 64";
            return false;
        }
        double ss = 0.0;
        for (size_t d = 0u; d < idx_hd; ++d) {
            if (!std::isfinite(ring[d]) || !std::isfinite(w_k_norm[d])) {
                err = "mongrelkv: non-finite indexer input";
                return false;
            }
            ss += static_cast<double>(ring[d]) * static_cast<double>(ring[d]);
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(idx_hd) + static_cast<double>(eps));
        for (size_t d = 0u; d < idx_hd; ++d) {
            float y = static_cast<float>(static_cast<double>(ring[d]) * inv * static_cast<double>(w_k_norm[d]));
            if (d < n_rot) y *= mscale;
            if (!std::isfinite(y)) {
                err = "mongrelkv: non-finite QSA idx_dead output";
                return false;
            }
            dead_out[d] = y;
        }
        return true;
    }
    if (!pooled || pooled_elems < idx_hd) {
        err = "mongrelkv: missing normalized indexer_pooled_keys[0] for n_pos >= 64";
        return false;
    }
    for (size_t d = 0u; d < idx_hd; ++d) {
        if (!std::isfinite(pooled[d])) {
            err = "mongrelkv: non-finite indexer_pooled_keys[0]";
            return false;
        }
        dead_out[d] = pooled[d];
    }
    return true;
}

}  // namespace basalt::core
