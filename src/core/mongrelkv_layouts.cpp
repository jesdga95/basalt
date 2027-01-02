// src/core/mongrelkv_layouts.cpp - Gemma 4 MKKV wire/FP32 -> F16/F8/NVFP4 layout converters
// (with optional on-the-fly FP64 RoPE rebasing, v1.2.1 FWHT V inverse rotation, and F16C acceleration).
#include "basalt/core/mongrelkv.hpp"
#include "basalt/core/mongrelkv_parallel.hpp"
#include "basalt/platform/compiler.hpp"
#include "mongrelkv_layouts_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(BASALT_ARCH_X86)
#include <immintrin.h>
#endif

namespace basalt::core {
namespace {

using detail::f16_to_f32_finite_inline;
using detail::f32_to_f16_finite_scalar;
using detail::read_u16_le;
using detail::u8_to_i8;

#if defined(BASALT_ARCH_X86)
BASALT_TARGET_AVX2_FMA_F16C
bool f32_to_f16_finite_row_avx2_f16c(const float* src, int n, uint16_t* dst) {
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

BASALT_TARGET_AVX2_FMA_F16C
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

bool has_avx2_f16c() {
    static const bool ok = basalt::platform::cpu_has_avx2();
    return ok;
}
#endif

inline bool bf16_to_f16_finite_row(const uint8_t* src_le, int n, uint16_t* dst) {
#if defined(BASALT_ARCH_X86)
    if (has_avx2_f16c()) return bf16_to_f16_finite_row_avx2_f16c(src_le, n, dst);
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
    else if (a <= 1.75f) m = 3u;
    else if (a <= 2.5f) m = 4u;
    else if (a <= 3.5f) m = 5u;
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
        if (!detail::f32_to_f16_finite_row(src, hd, reinterpret_cast<uint16_t*>(dst))) {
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

inline bool resolve_gemma4_plane_quant(mk_mkkv_quant_t layer_quant, bool is_v_plane,
                                       mk_mkkv_quant_t& storage_q, bool& apply_inv_fwht, std::string& err) {
    apply_inv_fwht = false;
    switch (layer_quant) {
        case MK_MKKV_QUANT_BF16:
        case MK_MKKV_QUANT_INT8_G32:
        case MK_MKKV_QUANT_INT4_G32:
            storage_q = layer_quant;
            return true;
        case MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT:
            storage_q = is_v_plane ? MK_MKKV_QUANT_INT4_G32 : MK_MKKV_QUANT_INT8_G32;
            apply_inv_fwht = is_v_plane;
            return true;
        case MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT:
            storage_q = MK_MKKV_QUANT_INT4_G32;
            apply_inv_fwht = is_v_plane;
            return true;
        default:
            err = "mongrelkv: unsupported MKKV quant for Gemma 4 2-plane KV hydration";
            return false;
    }
}

// Decode one head vector [hd] (hd in {256, 512}, multiple of 32) from MKKV wire bytes into L1 float buffer.
inline bool decode_mkkv_wire_head_to_f32(const uint8_t* data, const uint8_t* scales_f16, mk_mkkv_quant_t layer_quant,
                                         bool is_v_plane, size_t head_vec_idx, int hd, float* out, std::string& err) {
    mk_mkkv_quant_t quant = MK_MKKV_QUANT_BF16;
    bool apply_inv_fwht = false;
    if (!resolve_gemma4_plane_quant(layer_quant, is_v_plane, quant, apply_inv_fwht, err)) return false;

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
        if (apply_inv_fwht) {
            const mk_status_t fst = mk_fwht_f32_rows(out, static_cast<size_t>(hd), 1u,
                                                     static_cast<size_t>(hd), out, static_cast<size_t>(hd));
            if (fst != MK_OK) {
                err = std::string("mongrelkv: inverse FWHT failed on MKKV V plane (") + mk_status_str(fst) + ")";
                return false;
            }
        }
        return true;
    }
    err = "mongrelkv: unsupported MKKV wire quant";
    return false;
}

// Direct wire -> packed Gemma 4 head without intermediate FP32 full-layer buffers.
inline bool pack_mkkv_wire_head_direct(const uint8_t* data, const uint8_t* scales_f16, mk_mkkv_quant_t layer_quant,
                                       bool is_v_plane, size_t head_vec_idx, int hd, Gemma4KvPacking fmt,
                                       bool apply_hadamard256, uint8_t* dst, std::string& err) {
    if (layer_quant == MK_MKKV_QUANT_BF16 && fmt == Gemma4KvPacking::F16) {
        const uint8_t* p = data + head_vec_idx * static_cast<size_t>(hd) * 2u;
        if (!bf16_to_f16_finite_row(p, hd, reinterpret_cast<uint16_t*>(dst))) {
            err = "mongrelkv: non-finite or overflowing BF16->F16 element in MKKV wire";
            return false;
        }
        return true;
    }
    if (layer_quant == MK_MKKV_QUANT_BF16 && fmt == Gemma4KvPacking::F8) {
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
    if (!decode_mkkv_wire_head_to_f32(data, scales_f16, layer_quant, is_v_plane, head_vec_idx, hd, buf, err)) {
        return false;
    }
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

}  // namespace

namespace detail {

bool f32_to_f16_finite_row(const float* src, int n, uint16_t* dst) {
#if defined(BASALT_ARCH_X86)
    if (has_avx2_f16c()) return f32_to_f16_finite_row_avx2_f16c(src, n, dst);
#endif
    for (int i = 0; i < n; ++i) {
        if (!f32_to_f16_finite_scalar(src[i], dst[i])) return false;
    }
    return true;
}

}  // namespace detail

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
    if (page.is_mla || page.scope == MK_SCOPE_GENERIC_MLA) {
        err = "mongrelkv: Gemma 4 does not support K-only generic_mla MKKV pages";
        return false;
    }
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
        if (lv.is_mla) {
            err = "mongrelkv: Gemma 4 does not support K-only generic_mla MKKV layers";
            return false;
        }
        if (lv.head_dim != 256u && lv.head_dim != 512u) {
            err = "mongrelkv: invalid Gemma 4 KV head dimensions";
            return false;
        }
        const size_t elems = n_tok * n_kv * static_cast<size_t>(lv.head_dim);
        const bool use_wire = lv.has_wire() && !page.raw_wire.empty();
        if (use_wire) {
            mk_mkkv_quant_t sq = MK_MKKV_QUANT_BF16;
            bool inv_fwht = false;
            if (!resolve_gemma4_plane_quant(lv.quant, false, sq, inv_fwht, err)) return false;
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
                            if (!decode_mkkv_wire_head_to_f32(k_wire, ks_wire, lv.quant, false, vec_idx, hd, k_buf, lerr) ||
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
                            if (!pack_mkkv_wire_head_direct(k_wire, ks_wire, lv.quant, false, vec_idx, hd, fmt,
                                                            dst.apply_hadamard256_k, dst.k_out + dst_off, lerr)) {
                                return false;
                            }
                        }
                        if (!pack_mkkv_wire_head_direct(v_wire, vs_wire, lv.quant, true, vec_idx, hd, fmt, false,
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

}  // namespace basalt::core
