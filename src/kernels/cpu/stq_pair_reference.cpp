// PAIR1 codebook, dequantization and FP64 projection shared by the backend parity tests.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"
#include "stq_pair_layout.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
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
        const uint16_t w1 = half_sum_scaled(stq_pair::rotl32(product, p.rot) & p.mask1);
        const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
        w[16 * in + out] = f32_from_f16(w0);
        w[16 * (in + 1) + out] = f32_from_f16(w1);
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
    w1 = half_sum_scaled(stq_pair::rotl32(product, p.rot) & p.mask1);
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
            decode_tile(stq_pair::tile_at(w, n, n_in, kt, nt), n, window, stq_pair_row(n), wv);
            for (int i = 0; i < 16; ++i)
                for (int o = 0; o < 16; ++o) out[(size_t) (16 * nt + o) * n_in + 16 * kt + i] = wv[16 * i + o];
        }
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
    if (n == 0 || n_in <= 0 || n_out <= 0 || n_in % kExl3Had || n_out % kExl3Had || nt < 1) {
        basalt::log::error("basalt", "stq_dense_ref_f64: unsupported type %d, shape %dx%d, nt %d", type, n_out, n_in, nt);
        std::abort();
    }
    const StqPair& p = stq_pair_row(n);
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
            decode_tile(stq_pair::tile_at(w, n, n_in, kt, band), n, window, p, wv);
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

}  // namespace basalt::kernels::cpu
