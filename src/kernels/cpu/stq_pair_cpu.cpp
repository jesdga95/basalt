// src/kernels/cpu/stq_pair_cpu.cpp - the STQ-Trellis (PAIR1) reference: the pair codebook, the tile codewords, the
// reference dequantizer and the scalar rows.  See include/basalt/kernels/cpu/exl3_cpu.hpp for the format; the AVX2 and
// AVX-512 kernels are in stq_pair_avx2.cpp and stq_pair_avx512.cpp and compute the same floats.
//
// PAIR1 is EXL3's trellis with a pair codebook: one codeword (the odd weight's 16-bit window) decodes to two fp16
// weights (each an exact integer multiple of 1/4096 with |w * 4096| <= 15464), and the tiles are stored pair-major
// [OT/2][IT][2][n].  The activation is prepared by stq_prep: H (suh * x) quantized directly to signed 15-bit q15
// (|qi| <= 16384) with a scale d[b] = amax / 16384 per 128-value block.  Every ISA (scalar, AVX2, AVX2-VNNI, AVX-512)
// accumulates the same 4-quarter int32 sums (8 products/lane, strictly overflow-free) and reduces them in identical
// order before fma(s, d[b] / 4096, acc), making all CPU ISAs bit-exact with one another.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace basalt::kernels::cpu {
namespace {

// PAIR1_ROWS, verbatim from Sushi's src/exl3/expert_exl3.zig (one row per even rate n = 24, 26, ..., 64; scale 4096),
// with n = 16, 18, 20, 22 prepended reusing the n24/n26 row.
constexpr StqPair kPairRows[25] = {
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n16
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n18
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n20
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n22
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n24
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n26
    {0x7AA2BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n28
    {0x7B229E11u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n30
    {0x3B22BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n32
    {0x46C63E17u, 19, 0x8F9A8E6E, 0x8E258FFEu},   // n34
    {0x46C63E17u, 19, 0x8F9A8E6E, 0x8E258FFEu},   // n36
    {0x46C63E17u, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n38
    {0x46C63E17u, 19, 0x8F9A8E6E, 0x8E258FFEu},   // n40
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n42
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n44
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n46
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n48
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n50
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n52
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n54
    {0x82439F67u, 19, 0x8E6E8F9A, 0x8E258FAEu},   // n56
    {0xE2C7FC0Du, 19, 0x8F408FB0, 0x8F918F89u},   // n58
    {0xE2C7FC0Du, 19, 0x8F408FA0, 0x8F118FC9u},   // n60
    {0xE2C7FC0Du, 19, 0x8F408FA0, 0x8F118FC9u},   // n62
    {0xE2C7FC0Du, 19, 0x8F408FA0, 0x8F118FC9u},   // n64
};

constexpr uint32_t kPairScale = 4096;

uint32_t rotl32(uint32_t v, uint32_t r) { return (v << r) | (v >> (32 - r)); }

// halfSumScaled: the two halves of h as fp16, their fp16 sum, then the scale (an exact power of two) and one more
// fp16 rounding.  The scalar path rounds through f16_bits' round-to-nearest-even conversions, as the reference does.
inline uint16_t half_sum_scaled(uint32_t h) {
    const float lo = f32_from_f16((uint16_t) (h & 0xffffu));
    const float hi = f32_from_f16((uint16_t) (h >> 16));
    const uint16_t sum = f16_from_f32(lo + hi);
    return f16_from_f32(f32_from_f16(sum) * (float) kPairScale);
}

// the `window`-bit window ending at bit e of a tail-biting tile of n/2 uint32 words
inline uint32_t window_bits(const uint8_t* tile, int n, int window, int e) {
    const int nw = n / 2;
    const int hi = (e - 1) / 32, lo = (hi + nw - 1) % nw;
    uint32_t a, b;
    std::memcpy(&a, tile + 4 * lo, 4);
    std::memcpy(&b, tile + 4 * hi, 4);
    const uint64_t v = ((uint64_t) a << 32) | b;
    return (uint32_t) (v >> ((hi + 1) * 32 - e)) & ((1u << window) - 1u);
}

// One tile's 256 weights, w[input * 16 + output].  Pair j's codeword decodes to inputs in and in + 1 at output out
// (tensorCorePerm): in = 2 ((j / 4) % 4) + 8 (j % 2), out = j / 16 + 8 ((j % 4) / 2).
void decode_tile(const uint8_t* tile, int n, int window, const StqPair& p, float w[256]) {
    uint32_t cw[128];
    stq_tile_codewords(tile, n, window, cw);
    for (int j = 0; j < 128; ++j) {
        const uint32_t product = cw[j] * p.mult;
        const uint16_t w0 = half_sum_scaled(product & p.mask0);
        const uint16_t w1 = half_sum_scaled(rotl32(product, p.rot) & p.mask1);
        const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
        w[16 * in + out] = f32_from_f16(w0);
        w[16 * (in + 1) + out] = f32_from_f16(w1);
    }
}

// pair-major tile (kt, nt) of a matrix: [OT/2][IT][2][n] u16, so a tile is 2 n bytes
inline const uint8_t* tile_at(const uint8_t* w, int n, int n_in, int kt, int nt) {
    const int it = n_in / 16;
    return w + (size_t) ((nt / 2) * it + kt) * 4 * n + (size_t) (nt % 2) * 2 * n;
}

// Pure-integer exact FP16 half decode scaled by 2^24 (matches half_signed_from_raw in AVX2 / AVX-512 bit-for-bit).
inline int32_t int_half_signed(uint16_t raw, uint16_t mask_abs) noexcept {
    const int32_t x = (int32_t) (raw & mask_abs);
    const int32_t u = x + (x > 2048 ? x - 2048 : 0);
    const int32_t mag = u + (u > 4096 ? u - 4096 : 0);
    return (raw & 0x8000u) ? -mag : mag;
}

void decode_tile_i32(const uint8_t* tile, int n, int window, const StqPair& p, int32_t wq[256]) {
    uint32_t cw[128];
    stq_tile_codewords(tile, n, window, cw);
    const uint16_t m0_lo = (uint16_t) (p.mask0 & 0x0fffu);
    const uint16_t m0_hi = (uint16_t) ((p.mask0 >> 16) & 0x0fffu);
    const uint16_t m1_lo = (uint16_t) (p.mask1 & 0x0fffu);
    const uint16_t m1_hi = (uint16_t) ((p.mask1 >> 16) & 0x0fffu);
    for (int j = 0; j < 128; ++j) {
        const uint32_t prod = cw[j] * p.mult;
        const uint32_t rot = rotl32(prod, p.rot);
        const int32_t w0 = int_half_signed((uint16_t) prod, m0_lo) + int_half_signed((uint16_t) (prod >> 16), m0_hi);
        const int32_t w1 = int_half_signed((uint16_t) rot, m1_lo) + int_half_signed((uint16_t) (rot >> 16), m1_hi);
        const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
        wq[16 * in + out] = w0;
        wq[16 * (in + 1) + out] = w1;
    }
}

void rows_scalar(int n, int window, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out,
                 int r0, int r1) {
    constexpr float kInvBlockScale = 1.0f / 4096.0f;
    const int it = n_in / 16;
    const StqPair& p = stq_pair_row(n);
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        float acc[kExl3MaxTokens][16] = {};
        for (int b = 0; b < it / 8; ++b) {
            float blk[kExl3MaxTokens][16][4] = {};
            // Match the SIMD 4-quarter int32 accumulation (8 products/lane, |w*4096| <= 15464, |qi| <= 16384)
            // and 4-lane horizontal pair reduction so scalar is bit-exact with AVX2 / AVX2-VNNI / AVX-512.
            for (int kh = 0; kh < 4; ++kh) {
                int32_t qacc[kExl3MaxTokens][16][4] = {};
                for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                    const int kt = 8 * b + k;
                    int32_t wq[256];
                    decode_tile_i32(tile_at(w, n, n_in, kt, band), n, window, p, wq);
                    for (int t = 0; t < nt; ++t) {
                        const int16_t* q = a[t]->qi + 16 * kt;
                        for (int o = 0; o < 16; ++o) {
                            qacc[t][o][0] += wq[16 * 0 + o] * q[0] + wq[16 * 1 + o] * q[1] +
                                             wq[16 * 4 + o] * q[4] + wq[16 * 5 + o] * q[5];
                            qacc[t][o][1] += wq[16 * 2 + o] * q[2] + wq[16 * 3 + o] * q[3] +
                                             wq[16 * 6 + o] * q[6] + wq[16 * 7 + o] * q[7];
                            qacc[t][o][2] += wq[16 * 8 + o] * q[8] + wq[16 * 9 + o] * q[9] +
                                             wq[16 * 12 + o] * q[12] + wq[16 * 13 + o] * q[13];
                            qacc[t][o][3] += wq[16 * 10 + o] * q[10] + wq[16 * 11 + o] * q[11] +
                                             wq[16 * 14 + o] * q[14] + wq[16 * 15 + o] * q[15];
                        }
                    }
                }
                for (int t = 0; t < nt; ++t)
                    for (int o = 0; o < 16; ++o)
                        for (int lane = 0; lane < 4; ++lane) blk[t][o][lane] += (float) qacc[t][o][lane];
            }
            for (int t = 0; t < nt; ++t) {
                const float d = a[t]->d[b] * kInvBlockScale;
                for (int o = 0; o < 16; ++o) {
                    const float s = (blk[t][o][0] + blk[t][o][2]) + (blk[t][o][1] + blk[t][o][3]);
                    acc[t][o] = std::fma(s, d, acc[t][o]);
                }
            }
        }
        for (int t = 0; t < nt; ++t)
            for (int o = 0; o < 16; ++o) out[t][16 * band + o] = acc[t][o];
    }
}

}  // namespace

const StqPair& stq_pair_row(int n) {
    if (n < kStqPairMinN || n > kStqPairMaxN || n % 2) {
        basalt::log::error("basalt", "stq_pair_row: rate n %d is not an even PAIR1 rate", n);
        std::abort();
    }
    return kPairRows[(n - kStqPairMinN) / 2];
}

void stq_decode_pair(uint32_t codeword, const StqPair& p, uint16_t& w0, uint16_t& w1) noexcept {
    const uint32_t product = codeword * p.mult;
    w0 = half_sum_scaled(product & p.mask0);
    w1 = half_sum_scaled(rotl32(product, p.rot) & p.mask1);
}

void stq_tile_codewords(const uint8_t* tile, int n, int window, uint32_t cw[128]) noexcept {
    for (int j = 0; j < 128; ++j) cw[j] = window_bits(tile, n, window, ((2 * j + 2) * n) >> 4);
}

void stq_tile_codewords(const uint8_t* tile, int n, uint16_t cw[128]) noexcept {
    uint32_t wc[128];
    stq_tile_codewords(tile, n, kStqPairWindow, wc);
    for (int j = 0; j < 128; ++j) cw[j] = (uint16_t) wc[j];
}

void stq_dequant_inner(int type, const uint8_t* w, int n_in, int n_out, float* out) {
    const int n = stq_pair_n(type), window = stq_pair_window(type), it = n_in / 16, ot = n_out / 16;
    float wv[256];
    for (int nt = 0; nt < ot; ++nt)
        for (int kt = 0; kt < it; ++kt) {
            decode_tile(tile_at(w, n, n_in, kt, nt), n, window, stq_pair_row(n), wv);
            for (int i = 0; i < 16; ++i)
                for (int o = 0; o < 16; ++o) out[(size_t) (16 * nt + o) * n_in + 16 * kt + i] = wv[16 * i + o];
        }
}

void stq_rows(Exl3Isa isa, int type, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out,
              int r0, int r1) {
    const int n = stq_pair_n(type);
    const int window = stq_pair_window(type);
    if (n == 0 || !exl3_isa_ok(isa) || nt < 1 || nt > kExl3MaxTokens || n_in > kExl3MaxN || n_in % kExl3Had ||
        (r0 | r1) % 16) {
        basalt::log::error("basalt", "stq_rows: type %d, isa %d, %d tokens, n_in %d, rows [%d, %d) are not supported", type,
                           (int) isa, nt, n_in, r0, r1);
        std::abort();
    }
    if constexpr (platform::kArm64) {
        if (isa == Exl3Isa::neon) {
            exl3_detail::stq_rows_neon(n, w, n_in, a, nt, out, r0, r1, window);
            return;
        }
    }
    if (isa == Exl3Isa::avx512) exl3_detail::stq_rows_avx512(n, w, n_in, a, nt, out, r0, r1, window);
    else if (isa == Exl3Isa::avx2) {
        static const bool vnni = cpu_avxvnni_ok();
        if (vnni) exl3_detail::stq_rows_avx2_vnni(n, w, n_in, a, nt, out, r0, r1, window);
        else exl3_detail::stq_rows_avx2(n, w, n_in, a, nt, out, r0, r1, window);
    } else rows_scalar(n, window, w, n_in, a, nt, out, r0, r1);
}

namespace {

struct Scratch {
    Exl3Act a[kExl3MaxTokens];
    alignas(64) float v[2][kExl3MaxTokens][kExl3MaxN];
};
Scratch& scratch() {
    thread_local std::unique_ptr<Scratch> s(new Scratch);
    return *s;
}
int up16(int r) { return (r + 15) / 16 * 16; }
int up32(int r) { return (r + 31) / 32 * 32; }
int up128(int r) { return (r + kExl3Had - 1) / kExl3Had * kExl3Had; }

// one group of at most kExl3MaxTokens tokens, rows [r0, r1) already rounded
void gu_group(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt, float* const* ff,
              int r0, int r1) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const uint8_t* vec = blob + f.bytes - f.tail;
    const uint8_t* suh[2] = {vec, vec + 2 * (ne + nf)};
    const uint8_t* svh[2] = {vec + 2 * ne, vec + 2 * (2 * ne + nf)};
    Scratch& s = scratch();
    for (int m = 0; m < 2; ++m) {
        const Exl3Act* ap[kExl3MaxTokens];
        float* vp[kExl3MaxTokens];
        for (int t = 0; t < nt; ++t) {
            stq_prep(isa, x[t], suh[m], ne, s.a[t]);
            ap[t] = &s.a[t];
            vp[t] = s.v[m][t];
        }
        stq_rows(isa, f.gu_type, blob + (m ? f.up_off : 0), ne, ap, nt, vp, r0, r1);
        for (int t = 0; t < nt; ++t) exl3_finish(isa, s.v[m][t], svh[m], r0, r1);
    }
    const SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    for (int t = 0; t < nt; ++t)
        for (int r = r0; r < r1; ++r) ff[t][r] = swiglu(glu, s.v[0][t][r], s.v[1][t][r]);
}

void down_group(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt,
                float* const* out, int r0, int r1) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const uint8_t* vec = blob + f.bytes - f.tail + 4 * (ne + nf);   // suh_d, then svh_d
    Scratch& s = scratch();
    const Exl3Act* ap[kExl3MaxTokens];
    for (int t = 0; t < nt; ++t) {
        stq_prep(isa, h[t], vec, nf, s.a[t]);
        ap[t] = &s.a[t];
    }
    stq_rows(isa, f.d_type, blob + f.down_off, nf, ap, nt, out, r0, r1);
    for (int t = 0; t < nt; ++t) exl3_finish(isa, out[t], vec + 2 * nf, r0, r1);
}

}  // namespace

void stq_gu_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                 float* const* ff, int r0, int r1) {
    r0 = up128(r0);
    r1 = up128(r1);
    if (r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxTokens)   // the scratch holds kExl3MaxTokens tokens
        gu_group(isa, f, blob, x + t0, std::min(nt - t0, kExl3MaxTokens), ff + t0, r0, r1);
}

void stq_gu_rows_raw(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                     float* const* g_out, float* const* u_out, int r0, int r1) {
    r0 = up16(r0);
    r1 = up16(r1);
    if (r0 >= r1) return;
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const uint8_t* vec = blob + f.bytes - f.tail;
    const uint8_t* suh[2] = {vec, vec + 2 * (ne + nf)};
    Scratch& s = scratch();
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxTokens) {
        const int n = std::min(nt - t0, kExl3MaxTokens);
        for (int m = 0; m < 2; ++m) {
            const Exl3Act* ap[kExl3MaxTokens];
            for (int t = 0; t < n; ++t) {
                stq_prep(isa, x[t0 + t], suh[m], ne, s.a[t]);
                ap[t] = &s.a[t];
            }
            stq_rows(isa, f.gu_type, blob + (m ? f.up_off : 0), ne, ap, n, (m ? u_out : g_out) + t0, r0, r1);
        }
    }
}

void stq_gu_rows_prepped_one(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* act, int nt,
                             float* const* out, int r0, int r1, bool up) {
    // Pair-major PAIR1 tiles group two 16-row output bands; align pool slices to 32 rows when n_ff permits so
    // every slice keeps 100% band pairing in stq_pair_avx2.
    if (f.n_ff % 32 == 0) {
        r0 = up32(r0);
        r1 = up32(r1);
    } else {
        r0 = up16(r0);
        r1 = up16(r1);
    }
    if (r0 >= r1) return;
    const int ne = (int) f.n_embd;
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxTokens)
        stq_rows(isa, f.gu_type, blob + (up ? f.up_off : 0), ne, act + t0, std::min(nt - t0, kExl3MaxTokens), out + t0,
                 r0, r1);
}

void stq_gu_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* g_act,
                         const Exl3Act* const* u_act, int nt, float* const* g_out, float* const* u_out, int r0, int r1) {
    stq_gu_rows_prepped_one(isa, f, blob, g_act, nt, g_out, r0, r1, false);
    stq_gu_rows_prepped_one(isa, f, blob, u_act, nt, u_out, r0, r1, true);
}

void stq_down_rows_prepped_raw(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* d_act, int nt,
                               float* const* out, int r0, int r1) {
    r0 = up32(r0);
    r1 = up32(r1);
    if (r0 >= r1) return;
    const int nf = (int) f.n_ff;
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxTokens)
        stq_rows(isa, f.d_type, blob + f.down_off, nf, d_act + t0, std::min(nt - t0, kExl3MaxTokens), out + t0, r0, r1);
}

void stq_down_finish_blocks(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* out, int b0,
                            int b1) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const uint8_t* svh_d = blob + f.bytes - f.tail + 4 * (ne + nf) + 2 * nf;
    for (int t = 0; t < nt; ++t) exl3_finish(isa, out[t], svh_d, b0 * kExl3Had, b1 * kExl3Had);
}

void stq_down_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* d_act, int nt,
                           float* const* out, int r0, int r1) {
    r0 = up128(r0);
    r1 = up128(r1);
    if (r0 >= r1) return;
    stq_down_rows_prepped_raw(isa, f, blob, d_act, nt, out, r0, r1);
    stq_down_finish_blocks(isa, f, blob, nt, out, r0 / kExl3Had, r1 / kExl3Had);
}

void stq_gu_finish_swiglu(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* g_buf,
                          float* const* u_buf, float* const* ff) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const uint8_t* vec = blob + f.bytes - f.tail;
    const uint8_t* svh_g = vec + 2 * ne;
    const uint8_t* svh_u = vec + 2 * (2 * ne + nf);
    const SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    for (int t = 0; t < nt; ++t) {
        exl3_finish(isa, g_buf[t], svh_g, 0, nf);
        exl3_finish(isa, u_buf[t], svh_u, 0, nf);
        for (int r = 0; r < nf; ++r) ff[t][r] = swiglu(glu, g_buf[t][r], u_buf[t][r]);
    }
}

void stq_gu_finish_prep_blocks(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* g_buf,
                               float* const* u_buf, Exl3Act* const* d_act, int b0, int b1) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const uint8_t* vec = blob + f.bytes - f.tail;
    const uint8_t* svh_g = vec + 2 * ne;
    const uint8_t* svh_u = vec + 2 * (2 * ne + nf);
    const uint8_t* suh_d = vec + 4 * (ne + nf);
    const SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    const int r0 = b0 * kExl3Had, r1 = b1 * kExl3Had;
    for (int t = 0; t < nt; ++t) {
        exl3_finish(isa, g_buf[t], svh_g, r0, r1);
        exl3_finish(isa, u_buf[t], svh_u, r0, r1);
        for (int r = r0; r < r1; ++r) g_buf[t][r] = swiglu(glu, g_buf[t][r], u_buf[t][r]);
        stq_prep_blocks(isa, g_buf[t], suh_d, b0, b1, *d_act[t]);
    }
}

void stq_down_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt,
                   float* const* out, int r0, int r1) {
    r0 = up128(r0);
    r1 = up128(r1);
    if (r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxTokens)
        down_group(isa, f, blob, h + t0, std::min(nt - t0, kExl3MaxTokens), out + t0, r0, r1);
}

namespace {
void hadamard128_f64(double* v, int n) {
    const double scale = 1.0 / std::sqrt((double) kExl3Had);
    for (int b0 = 0; b0 < n; b0 += kExl3Had) {
        double* blk = v + b0;
        for (int len = 1; len < kExl3Had; len <<= 1)
            for (int i = 0; i < kExl3Had; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const double a = blk[j], c = blk[j + len];
                    blk[j] = a + c;
                    blk[j + len] = a - c;
                }
        for (int i = 0; i < kExl3Had; ++i) blk[i] *= scale;
    }
}
}  // namespace

void stq_dense_ref_f64(int type, const uint8_t* w, const uint16_t* suh_f16, const uint16_t* svh_f16, int n_in,
                       int n_out, const float* x, int ld_x, int nt, float* y, int ld_y) {
    const int n = stq_pair_n(type), window = stq_pair_window(type);
    const int k2 = dense_exl3_k2(type);
    if ((n == 0 && k2 == 0) || n_in <= 0 || n_out <= 0 || n_in % kExl3Had || n_out % kExl3Had || nt < 1) {
        basalt::log::error("basalt", "stq_dense_ref_f64: unsupported type %d, shape %dx%d, nt %d", type, n_out, n_in, nt);
        std::abort();
    }
    if (k2 & 1) {
        basalt::log::error("basalt", "stq_dense_ref_f64: dense EXL3 type %d has odd k2 %d (CPU refs take even k2 only)",
                           type, k2);
        std::abort();
    }
    const StqPair pair = k2 ? StqPair{0, 0, 0, 0} : stq_pair_row(n);
    const StqPair& p = pair;
    std::vector<double> ax((size_t) nt * (size_t) n_in);
    for (int t = 0; t < nt; ++t) {
        double* dst = ax.data() + (size_t) t * (size_t) n_in;
        const float* src = x + (size_t) t * (size_t) ld_x;
        for (int i = 0; i < n_in; ++i) dst[i] = (double) src[i] * (double) f32_from_f16(suh_f16[i]);
        hadamard128_f64(dst, n_in);
    }
    std::vector<double> u((size_t) nt * (size_t) n_out, 0.0);
    const int it = n_in / 16, ot = n_out / 16;
    float wv[256];
    for (int band = 0; band < ot; ++band) {
        for (int kt = 0; kt < it; ++kt) {
            if (k2) {
                // pair-major dense EXL3 trellis [rows/32][K/16][2][16*k2 bytes]: tile (band, kt) of band pair band/2
                // at byte offset (((band / 2) * it + kt) * 2 + (band % 2)) * 16 * k2; decode its 256 states in double.
                uint16_t st[256];
                exl3_tile_states(w + ((size_t) ((size_t) (band / 2) * (size_t) it + (size_t) kt) * 2u +
                                      (size_t) (band % 2)) * (size_t) (16 * k2), k2, st);
                for (int t = 0; t < 256; ++t)
                    wv[16 * (kExl3Perm[t] / 16) + kExl3Perm[t] % 16] = exl3_mul1_value(st[t]);
            } else {
                decode_tile(tile_at(w, n, n_in, kt, band), n, window, p, wv);
            }
            for (int t = 0; t < nt; ++t) {
                const double* at = ax.data() + (size_t) t * (size_t) n_in + 16 * kt;
                double* ut = u.data() + (size_t) t * (size_t) n_out + 16 * band;
                for (int i = 0; i < 16; ++i) {
                    const double a = at[i];
                    for (int o = 0; o < 16; ++o) ut[o] += (double) wv[16 * i + o] * a;
                }
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        double* ut = u.data() + (size_t) t * (size_t) n_out;
        hadamard128_f64(ut, n_out);
        float* yt = y + (size_t) t * (size_t) ld_y;
        for (int r = 0; r < n_out; ++r) yt[r] = (float) (ut[r] * (double) f32_from_f16(svh_f16[r]));
    }
}

void stq_dense_rows_cpu(Exl3Isa isa, int type, const uint8_t* w, const uint16_t* suh_f16, const uint16_t* svh_f16,
                        int n_in, int n_out, const float* x, int ld_x, int nt, float* y, int ld_y) {
    const int n = stq_pair_n(type);
    const int k2 = dense_exl3_k2(type);
    if ((n == 0 && k2 == 0) || !exl3_isa_ok(isa) || n_in <= 0 || n_out <= 0 || n_in % kExl3Had || n_out % kExl3Had ||
        nt < 1) {
        basalt::log::error("basalt", "stq_dense_rows_cpu: unsupported type %d, isa %d, shape %dx%d, nt %d", type, (int) isa,
                           n_out, n_in, nt);
        std::abort();
    }
    if (k2 & 1) {
        basalt::log::error("basalt", "stq_dense_rows_cpu: dense EXL3 type %d has odd k2 %d (CPU refs take even k2 only)",
                           type, k2);
        std::abort();
    }
    const uint8_t* suh_b = reinterpret_cast<const uint8_t*>(suh_f16);
    const uint8_t* svh_b = reinterpret_cast<const uint8_t*>(svh_f16);
    std::vector<Exl3Act> acts((size_t) kExl3MaxTokens);
    std::vector<float> u((size_t) kExl3MaxTokens * (size_t) n_out);
    if (k2) {
        // Dense EXL3 mul1: pair-major trellis [rows/32][K/16][2][16*k2 bytes], activation through exl3_prep, rows
        // through exl3_rows (type 160+k2, which takes flat output-major tiles [rows/16][K/16]), and exl3_finish
        // (H_128 * svh) per row. Each output band pair (32 rows) and K chunk is gathered from [pb][kt][2][W] into a
        // flat output-major slice [2][K chunk][tile], so the same gather serves matrices wider than kExl3MaxN.
        std::vector<float> chunk_u((size_t) kExl3MaxTokens * 32u);
        std::vector<uint8_t> mul1_slice;
        const int it_total = n_in / 16;
        const size_t tile_bytes = (size_t) (16 * k2);
        const int chunk_k = std::min(n_in, kExl3MaxN);
        mul1_slice.resize((size_t) 2 * (size_t) (chunk_k / 16) * tile_bytes);
        for (int t0 = 0; t0 < nt; t0 += kExl3MaxTokens) {
            const int gn = std::min(nt - t0, kExl3MaxTokens);
            const Exl3Act* ap[kExl3MaxTokens];
            float* up[kExl3MaxTokens];
            float* cp[kExl3MaxTokens];
            for (int t = 0; t < gn; ++t) {
                ap[t] = &acts[(size_t) t];
                up[t] = u.data() + (size_t) t * (size_t) n_out;
                cp[t] = chunk_u.data() + (size_t) t * 32u;
            }
            std::fill(u.begin(), u.begin() + (ptrdiff_t) ((size_t) gn * (size_t) n_out), 0.0f);
            for (int k0 = 0; k0 < n_in; k0 += kExl3MaxN) {
                const int ck = std::min(kExl3MaxN, n_in - k0);
                const int kt0 = k0 / 16, ckt = ck / 16;
                for (int t = 0; t < gn; ++t)
                    exl3_prep(isa, x + (size_t) (t0 + t) * (size_t) ld_x + k0, suh_b + 2 * (size_t) k0, ck,
                              acts[(size_t) t]);
                for (int pb = 0; pb < n_out / 32; ++pb) {
                    for (int b = 0; b < 2; ++b)
                        for (int k = 0; k < ckt; ++k) {
                            const uint8_t* src =
                                w + ((size_t) ((size_t) pb * (size_t) it_total + (size_t) (kt0 + k)) * 2u + (size_t) b) *
                                        tile_bytes;
                            std::memcpy(mul1_slice.data() + ((size_t) b * (size_t) ckt + (size_t) k) * tile_bytes, src,
                                        tile_bytes);
                        }
                    exl3_rows(isa, kExl3TypeBase + k2, mul1_slice.data(), ck, ap, gn, cp, 0, 32);
                    for (int t = 0; t < gn; ++t)
                        for (int r = 0; r < 32; ++r) up[t][32 * pb + r] += cp[t][r];
                }
            }
            for (int t = 0; t < gn; ++t) {
                exl3_finish(isa, up[t], svh_b, 0, n_out);
                std::memcpy(y + (size_t) (t0 + t) * (size_t) ld_y, up[t], (size_t) n_out * sizeof(float));
            }
        }
        return;
    }
    std::vector<float> chunk_u;
    std::vector<uint8_t> pair_slice;
    const int it_total = n_in / 16;
    if (n_in > kExl3MaxN) {
        chunk_u.resize((size_t) kExl3MaxTokens * 32u);
        pair_slice.resize((size_t) (kExl3MaxN / 16) * 4u * (size_t) n);
    }
    for (int t0 = 0; t0 < nt; t0 += kExl3MaxTokens) {
        const int gn = std::min(nt - t0, kExl3MaxTokens);
        const Exl3Act* ap[kExl3MaxTokens];
        float* up[kExl3MaxTokens];
        for (int t = 0; t < gn; ++t) {
            ap[t] = &acts[(size_t) t];
            up[t] = u.data() + (size_t) t * (size_t) n_out;
        }
        if (n_in <= kExl3MaxN) {
            for (int t = 0; t < gn; ++t) stq_prep(isa, x + (size_t) (t0 + t) * (size_t) ld_x, suh_b, n_in, acts[(size_t) t]);
            stq_rows(isa, type, w, n_in, ap, gn, up, 0, n_out);
        } else {
            std::fill(u.begin(), u.begin() + (ptrdiff_t) ((size_t) gn * (size_t) n_out), 0.0f);
            float* cp[kExl3MaxTokens];
            for (int t = 0; t < gn; ++t) cp[t] = chunk_u.data() + (size_t) t * 32u;
            for (int k0 = 0; k0 < n_in; k0 += kExl3MaxN) {
                const int ck = std::min(kExl3MaxN, n_in - k0);
                const int kt0 = k0 / 16, ckt = ck / 16;
                const size_t slice_bytes = (size_t) ckt * 4u * (size_t) n;
                for (int t = 0; t < gn; ++t)
                    stq_prep(isa, x + (size_t) (t0 + t) * (size_t) ld_x + k0, suh_b + 2 * (size_t) k0, ck, acts[(size_t) t]);
                for (int pb = 0; pb < n_out / 32; ++pb) {
                    const uint8_t* src = w + ((size_t) pb * (size_t) it_total + (size_t) kt0) * 4u * (size_t) n;
                    std::memcpy(pair_slice.data(), src, slice_bytes);
                    stq_rows(isa, type, pair_slice.data(), ck, ap, gn, cp, 0, 32);
                    for (int t = 0; t < gn; ++t)
                        for (int r = 0; r < 32; ++r) up[t][32 * pb + r] += cp[t][r];
                }
            }
        }
        for (int t = 0; t < gn; ++t) {
            exl3_finish(isa, up[t], svh_b, 0, n_out);
            std::memcpy(y + (size_t) (t0 + t) * (size_t) ld_y, up[t], (size_t) n_out * sizeof(float));
        }
    }
}

}  // namespace basalt::kernels::cpu
