// src/kernels/cpu/iq1s_many.hpp - IQ1_S experts for many rows at once (a prompt's), on AVX-512 with VNNI: the functions of iq1s_many_avx512.cpp, to be called behind cpu_avx512_ok().
//
// The decode kernels unpack a block of 256 weights again for every eight rows. Here a strip of an expert's rows is unpacked once and every token goes past it, in an order that keeps what is read again in the near caches:
// up to 96 matrix rows by at most 10 blocks are unpacked into the second cache, twelve tokens' inputs of those blocks stay in the first one.
//
// A weight is dw * ls * (g + s / 8): dw the block's scale, ls (1..15) and s (+-1) of its 32 weights, g (-1, 0, 1) from the grid. As bytes: a = 8 ls (g + 1) lies in 0..240, so vpdpbusd takes it with the token's signed bytes
// without a sign step, and 8 ls (g + s / 8) = a + ls (s - 8): the second part needs only the token's sums of 16 values. The integer sums are exact; a block's sum times dw d / 8 is added in fp32 as ggml does, in another order.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu::many {

constexpr int kBlock = 256;                 // weights and values of a block
constexpr int kPack = 256 + 64;             // a packed block: 256 bytes, then sixteen int16 (a token: its sums of 16 values; a weight row: ls (s - 8)) and zeros
constexpr int kTokens = 12;                 // tokens a pass
constexpr int kStrip = 96;                  // matrix rows unpacked at a time
constexpr int kPanel = 10;                  // blocks of a row at a time
/// The formats: IQ1_S as above. IQ1_M: the shift s has a sign for every eight weights and ls one value for sixteen, so 8 w = ls (8 g + s) = 2 ls (4 (g + 1) + [s > 0]) - 9 ls: the bytes are ls times 0, 1, 4, 5, 8 or 9. IQ2_XXS: w = dw / 8 ls (+-8, 25 or 43): the bytes
/// are 43 +- g, their sums of 32 weights take ls (1..31) as a product of integers.
enum class Form { iq1s, iq1m, iq2xxs };
static constexpr size_t block_bytes(Form f) { return f == Form::iq1s ? 50 : f == Form::iq1m ? 56 : 66; }   // a block of 256 weights in the pack

/// Bytes of a token's packed row of n values (a multiple of 256): its blocks, then a scale a block.
static inline size_t row_bytes(int64_t n) { return (size_t) (n / kBlock) * kPack + (((size_t) (n / kBlock) * 4 + 63) & ~(size_t) 63); }
static inline const float* row_scales(const uint8_t* p, int64_t n) { return (const float*) (p + (size_t) (n / kBlock) * kPack); }

/// A thread's own room.
struct Scratch {
    alignas(64) uint8_t a[2 * kStrip * kPanel * kPack];    // the strip's rows, unpacked: gate and up, or down
    alignas(64) uint8_t y[kTokens * kPanel * kPack];       // a pass's tokens, a panel of blocks
    alignas(64) float d[16 * kPanel];
    float dw[2 * kStrip * kPanel];
};

/// Bytes that this thread will need next, asked for a few lines at a time while it computes: an expert's bytes take 0.2 ms out of RAM, in which the cores would stand.
struct Ahead {
    const uint8_t* p[2] = {nullptr, nullptr};
    size_t left[2] = {0, 0};
    int each = 0;   // lines a call
};

/// A token's row as signed bytes, each block by its largest value (quantize_row_q8_K's rule).
void pack_row(const float* x, int64_t n, uint8_t* dst);
/// sums[m][r - r0][t] for matrix m < nm (w + m * w_off), rows [r0, r1), r1 - r0 <= kStrip, of n weights, and nt tokens (`y`: their packed rows); a row of sums has `stride` floats, a matrix kStrip rows.
/// `grid`: the format's (iq1s_grid for both IQ1, iq2xxs_grid).
void strip(Form f, const uint8_t* w, size_t w_off, int nm, size_t w_row, int64_t n, const uint64_t* grid, const uint8_t* const* y, int nt, int r0, int r1, float* sums, size_t stride, Scratch& k, Ahead next = {});
/// h = silu(g) u for a strip's sums, into the tokens' rows h[t][r0..r1). limit > 0: g at most that, u within +-that.
void glu(const float* g, const float* u, size_t stride, int nt, int r0, int r1, float limit, float* const* h);
/// One token's sums of a strip (`sums`: its column) into its output row, out[r0..r1): added times *a, or as they are without `a`.
void take(const float* sums, size_t stride, int r0, int r1, const float* a, float* out);

}  // namespace basalt::kernels::cpu::many
