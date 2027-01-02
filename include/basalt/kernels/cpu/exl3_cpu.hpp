// include/basalt/kernels/cpu/exl3_cpu.hpp - EXL3 routed experts (ExLlamaV3's trellis format, mul1 codebook) on the
// CPU: the scalar reference decoder and the decode-and-dot kernels, on AVX2 or plain C++.
//
// A matrix of n_in inputs and n_out outputs is W = diag(suh) H inner H diag(svh): suh / svh fp16 vectors, H the
// normalized Hadamard matrix per block of 128 inputs, inner a trellis (tools/convert/exl3.py has it in numpy). So
// y = (H (inner^T (H (suh * x)))) * svh, and an activation is transformed per expert and per matrix.
// inner is 16 x 16 tiles (16 inputs x 16 outputs), each a tail-biting bit stream of 256 steps of K bits (at K = KA + 0.5
// alternately KA and KA + 1), read as little-endian uint32 words, most significant bit first; step t's state is the 16
// bits that end at its last bit. Step t is input kExl3Perm[t] / 16, output kExl3Perm[t] % 16 of the tile.
// The mul1 codebook maps a state s to fp16(fma(1024 + S, 0x1eee, 0xc931)), S = bytesum(s * 0x83DCD12D mod 2^32).
// Type id kExl3TypeBase + 2 K. An expert blob is [gate | up | down | suh_g svh_g suh_u svh_u suh_d svh_d], each matrix
// output-major: tile (kt, nt) at nt * n_in/16 + kt. The arithmetic is the same on every ISA: see exl3_cpu.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

struct NativeFmt;

inline constexpr int kExl3TypeBase = 160;
inline constexpr int kExl3Had = 128;
inline constexpr int kExl3MaxN = 8192;                            ///< widest input
inline constexpr int kExl3MaxTokens = 8;                          ///< largest token group per call
inline constexpr uint32_t kExl3Mul1 = 0x83DCD12Du;
inline constexpr float kExl3KInv = 0.00676727294921875f;          ///< fp16 0x1eee
inline constexpr float kExl3KBias = -10.3828125f;                 ///< fp16 0xc931
inline constexpr float kExl3Offset = -0.0018157958984375f;        ///< 1534 k_inv + k_bias, exact
inline constexpr float kExl3MinAmax = 0x1p-100f;                  ///< a block below it is exact zeros (the GPU's rule)

/// Types kExl3TypeBase + 2 K for K = 1 .. 8 and 1.5 / 2.5 / 3.5.
inline bool exl3_supported(int type) noexcept {
    if (type < kExl3TypeBase + 2 || type > kExl3TypeBase + 16) return false;   // before the subtraction: no overflow
    const int k2 = type - kExl3TypeBase;
    return k2 % 2 == 0 || k2 <= 7;
}
/// The bitrate in half-bit units (2 K); 0 for any other type.
inline int exl3_k2(int type) noexcept { return exl3_supported(type) ? type - kExl3TypeBase : 0; }
/// Bytes of a matrix's trellis.
inline size_t exl3_matrix_bytes(int type, int64_t n_in, int64_t n_out) noexcept {
    return (size_t) (n_in * n_out * exl3_k2(type) / 16);
}
/// Bytes of an expert blob's six fp16 vectors.
inline size_t exl3_vec_bytes(int64_t n_embd, int64_t n_ff) noexcept { return (size_t) (6 * (n_embd + n_ff)); }

enum class Exl3Isa : int { scalar = 0, avx2 = 1, avx512 = 2, neon = 3 };
Exl3Isa exl3_isa();
bool exl3_isa_ok(Exl3Isa isa);
const char* exl3_isa_name(Exl3Isa isa);

/// Step -> tile element (input * 16 + output).
extern const uint8_t kExl3Perm[256];
/// The bit just past step t's last bit.
int exl3_step_end(int k2, int t) noexcept;
/// The 256 states of one tile (8 * k2 uint16).
void exl3_tile_states(const uint8_t* tile, int k2, uint16_t st[256]);
/// bytesum(state * 0x83DCD12D), 0 .. 1020.
inline int exl3_bytesum(uint32_t state) noexcept {
    const uint32_t x = state * kExl3Mul1;
    return (int) ((x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24));
}
/// The fp16 weight of a state whose bytesum is `sum` (0 .. 1020), as ExLlamaV3 computes it.
float exl3_mul1_of_sum(int sum) noexcept;
/// The fp16 weight of a state.
float exl3_mul1_value(uint32_t state) noexcept;
/// The reference: an output-major trellis decoded to its inner matrix, out[r * n_in + k] (row r = output).
void exl3_dequant_inner(int type, const uint8_t* w, int n_in, int n_out, float* out);

/// One activation ready for a matrix: H (suh * x) as int16 with a scale per 128-value block.
struct Exl3Act {
    /// per 16-input tile, the 16 values in the order the kernels' weight pairs meet them (each value twice)
    alignas(64) int16_t qp[kExl3MaxN / 16][32];
    /// the same 16 values in input order (0 .. 15): the PAIR1 codebook's weight is the value itself, so its kernels
    /// meet the inputs one by one instead of through the mul1 slot pairs
    alignas(64) int16_t qi[kExl3MaxN];
    alignas(64) float d[kExl3MaxN / kExl3Had];
    alignas(64) int32_t qs[kExl3MaxN / kExl3Had];   ///< per block, the sum of its int16 values
    float off;
};
/// qp slot -> the tile input it holds.
extern const uint8_t kExl3Slot[32];
void exl3_prep(Exl3Isa isa, const float* x, const uint8_t* suh_f16, int n, Exl3Act& a);
/// STQ PAIR1 activation prep: quantizes H (suh * x) directly to signed 15-bit q15 (`|qi| <= 16384`, `d = amax / 16384`)
/// and skips unused EXL3 `a.qp`/`qs`/`off`. Bit-exact across scalar, AVX2 and NEON.
void stq_prep(Exl3Isa isa, const float* x, const uint8_t* suh_f16, int n, Exl3Act& a);
/// stq_prep over the 128-element blocks [b0, b1) only. Blocks are independent, so preps of disjoint block ranges
/// together give the same `a` as one stq_prep.
void stq_prep_blocks(Exl3Isa isa, const float* x, const uint8_t* suh_f16, int b0, int b1, Exl3Act& a);
/// out[t][r] = inner_r . a[t] for rows [r0, r1), both multiples of 16; `w` is the matrix's trellis.
void exl3_rows(Exl3Isa isa, int type, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out,
               int r0, int r1);
/// In place over rows [r0, r1), both multiples of 128: v = H (v) * svh.
void exl3_finish(Exl3Isa isa, float* v, const uint8_t* svh_f16, int r0, int r1);

// ---- STQ-Trellis (PAIR1) -----------------------------------------------------------------------------------------
//
// PAIR1 is the same trellis architecture with two differences: one codeword decodes to a PAIR of weights (the odd
// weight's window), and the tiles are stored pair-major, [OT/2][IT][2][n], so an output pair's whole K range
// is one run.  The rate is the halfword count n (even, 16 .. 64): W16 type ids are kStqPairTypeBase + (n - 24) / 2
// for n >= 24 (192 .. 212) and kStqPairExtTypeBase + (n - 16) / 2 for n < 24 (213 .. 216); W18 type ids are
// kStqPairW18TypeBase + (n - 44) / 2 (217 .. 227, n 44 .. 64).  Both windows use the same PAIR1_ROWS table; only
// the codeword extraction widens (the bit window ending at ((2j + 2) n) >> 4 masked to `window` bits).
//
// decodePair(cw, row): product = cw * mult (uint32 wrap); w0 = halfSum(product & mask0); w1 = halfSum(rotl(product,
// rot) & mask1); halfSum(h) = f16(f16(h & 0xffff) + f16(h >> 16)), then * 4096 and one more f16 rounding.  The
// constants are Sushi's PAIR1_ROWS (expert_exl3.zig) verbatim; every ISA produces the same fp16 bits.
inline constexpr int kStqPairTypeBase = 192;
inline constexpr int kStqPairMinN = 16;
inline constexpr int kStqPairMaxN = 64;
inline constexpr int kStqPairExtTypeBase = 213;
inline constexpr int kStqPairExtCount = 4;
inline constexpr int kStqPairWindow = 16;
inline constexpr int kStqPairW18TypeBase = 217;
inline constexpr int kStqPairW18MinN = 44;
inline constexpr int kStqPairW18MaxN = 64;
inline constexpr int kStqPairW18Window = 18;
// A v8 plan groups by type, so equal rates with different windows need separate buckets.
inline constexpr int kStqPairRateCount = (kStqPairMaxN - kStqPairMinN) / 2 + 1 +
                                         (kStqPairW18MaxN - kStqPairW18MinN) / 2 + 1;
inline constexpr int kExl3MaxRateBuckets = 11 + kStqPairRateCount;  // 8 integer and 3 fractional EXL3 rates

/// Whether `type` is a W18 PAIR1 id (217..227).
inline bool stq_pair_is_w18(int type) noexcept {
    return type >= kStqPairW18TypeBase && type <= kStqPairW18TypeBase + (kStqPairW18MaxN - kStqPairW18MinN) / 2;
}
/// Types 192..212 (W16 n24..64), 213..216 (W16 n16..22) and 217..227 (W18 n44..64).
inline bool stq_pair_supported(int type) noexcept {
    if (type >= kStqPairTypeBase && type <= kStqPairTypeBase + (kStqPairMaxN - 24) / 2) return true;
    if (type >= kStqPairExtTypeBase && type < kStqPairExtTypeBase + kStqPairExtCount) return true;
    return stq_pair_is_w18(type);
}
/// The halfword count n of a PAIR1 type; 0 for any other type.
inline int stq_pair_n(int type) noexcept {
    if (type >= kStqPairTypeBase && type <= kStqPairTypeBase + (kStqPairMaxN - 24) / 2)
        return 24 + 2 * (type - kStqPairTypeBase);
    if (type >= kStqPairExtTypeBase && type < kStqPairExtTypeBase + kStqPairExtCount)
        return kStqPairMinN + 2 * (type - kStqPairExtTypeBase);
    if (stq_pair_is_w18(type)) return kStqPairW18MinN + 2 * (type - kStqPairW18TypeBase);
    return 0;
}
/// The type id of an even W16 PAIR1 rate n in 16 .. 64; 0 for any other n.
inline int stq_pair_type_from_n(int n) noexcept {
    if (n < kStqPairMinN || n > kStqPairMaxN || n % 2) return 0;
    return n < 24 ? kStqPairExtTypeBase + (n - kStqPairMinN) / 2 : kStqPairTypeBase + (n - 24) / 2;
}
/// The codeword window width of a PAIR1 type: 16 or 18; 0 for any other type.
inline int stq_pair_window(int type) noexcept {
    if (type >= kStqPairTypeBase && type <= kStqPairTypeBase + (kStqPairMaxN - 24) / 2) return kStqPairWindow;
    if (type >= kStqPairExtTypeBase && type < kStqPairExtTypeBase + kStqPairExtCount) return kStqPairWindow;
    if (stq_pair_is_w18(type)) return kStqPairW18Window;
    return 0;
}
/// Bytes of a matrix's pair-major trellis: (n_in/16) * (n_out/16) tiles of 2*n bytes = n_in * n_out * n / 128.
inline size_t stq_pair_matrix_bytes(int type, int64_t n_in, int64_t n_out) noexcept {
    return (size_t) (n_in * n_out * stq_pair_n(type) / 128);
}
/// The six fp16 vectors of a PAIR1 blob: the same layout as EXL3's.
inline size_t stq_pair_vec_bytes(int64_t n_embd, int64_t n_ff) noexcept { return exl3_vec_bytes(n_embd, n_ff); }

// ---- Dense EXL3 (mul1 codebook, single suh per part) ----------------------------------------------------------------
//
// The dense mul1 blob is a pair-major EXL3 trellis [rows/32][K/16][2][4 k2] u32: band pair pb, K-tile kt, then the
// two output tiles of the pair (tile b at byte (((pb * K/16 + kt) * 2 + b) * 16 k2), W = 4 k2 u32 = 8 k2 u16 per tile),
// NOT flat [rows/16][K/16] output-major order; followed by n_parts suh[K] fp16 vectors (1, or 4 for attn_qgkv: q,
// attn-gate, k, v) and svh[rows] fp16.
// Type id kDenseExl3TypeBase + k2; the single admission predicate admits k2 in {8,12} only (the rates the packer emits:
// even, so the CPU refs map them to EXL3 CPU types 160+k2, and rate_words 8*k2 <= 96 fits the 4*96-word staging
// buffers). The admitted dense ids are 232 and 236 (224+8, 224+12), both above the W18 PAIR1 range (217..227):
// ids 224..227 are W18 PAIR1 types and skip the dense check (pack.cpp), which refuses any other non-PAIR1 type in
// the 226..240 block with a clear error. exl3_supported (162..176) and stq_pair_supported (192..227) are not widened.
inline constexpr int kDenseExl3TypeBase = 224;

/// Whether `type` is an admitted dense EXL3 mul1 type (224 + k2): only k2 in {8,12}.
inline bool dense_exl3_supported(int type) noexcept {
    const int k2 = type - kDenseExl3TypeBase;
    return k2 == 8 || k2 == 12;
}
/// The half-bit-rate k2 of a dense EXL3 type; 0 for any other type.
inline int dense_exl3_k2(int type) noexcept { return dense_exl3_supported(type) ? type - kDenseExl3TypeBase : 0; }
/// Bytes of a dense EXL3 matrix blob: trellis rows*K*k2/16 + n_parts suh[K] + svh[rows] fp16.
inline size_t dense_exl3_matrix_bytes(int k2, int64_t n_in, int64_t n_out, int n_parts = 1) noexcept {
    return (size_t) (n_in * n_out * k2 / 16) + (size_t) (2 * (n_parts * n_in + n_out));
}

/// One row of the PAIR1 codebook: the constants of a rate n, scale always 4096.
struct StqPair {
    uint32_t mult;
    uint32_t rot;
    uint32_t mask0, mask1;
};
/// The row of rate n; aborts on an odd or out-of-range rate (a caller bug: the type ids are even by construction).
const StqPair& stq_pair_row(int n);
/// The two fp16 bits of a codeword (16 or 18 bits), as the reference computes them.
void stq_decode_pair(uint32_t codeword, const StqPair& p, uint16_t& w0, uint16_t& w1) noexcept;
/// The 128 W16 codewords of a pair-major tile (the odd weight's window of each pair), tail-biting.
void stq_tile_codewords(const uint8_t* tile, int n, uint16_t cw[128]) noexcept;
/// The 128 codewords of a pair-major tile at window width `window` (16 or 18), tail-biting.
void stq_tile_codewords(const uint8_t* tile, int n, int window, uint32_t cw[128]) noexcept;
/// The reference: a pair-major trellis decoded to its inner matrix, out[r * n_in + k] (row r = output).
void stq_dequant_inner(int type, const uint8_t* w, int n_in, int n_out, float* out);
/// The PAIR1 rows: out[t][r] = inner_r . a[t] for rows [r0, r1), both multiples of 16; `w` is the pair-major trellis.
/// The activation must be prepared by stq_prep (`|qi| <= 16384`, `d = amax / 16384`). Bit-exact across scalar/AVX2/AVX-512/NEON.
void stq_rows(Exl3Isa isa, int type, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out,
              int r0, int r1);
/// Gate, up and SwiGLU of one PAIR1 blob; the same contract as exl3_gu_rows.
void stq_gu_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt, float* const* ff,
                 int r0, int r1);
/// The raw gate/up rows and the SwiGLU finish, as exl3_gu_rows_raw / exl3_gu_finish_swiglu.
void stq_gu_rows_raw(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                     float* const* g_out, float* const* u_out, int r0, int r1);
/// Same as stq_gu_rows_raw / stq_down_rows using caller-prepped Exl3Act arrays (avoids repeating exl3_prep per pool slice).
void stq_gu_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* g_act,
                         const Exl3Act* const* u_act, int nt, float* const* g_out, float* const* u_out, int r0, int r1);
void stq_down_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* d_act, int nt,
                           float* const* out, int r0, int r1);
/// The gate (`up` false) or the up matrix of stq_gu_rows_prepped alone: the same rows and values.
void stq_gu_rows_prepped_one(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* act, int nt,
                             float* const* out, int r0, int r1, bool up);
/// stq_down_rows_prepped in two steps: the rows [r0, r1), both rounded up to 32, before the output's Hadamard; then,
/// once all their rows are there, the finish of the 128-row output blocks [b0, b1).
void stq_down_rows_prepped_raw(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* d_act, int nt,
                               float* const* out, int r0, int r1);
void stq_down_finish_blocks(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* out, int b0,
                            int b1);
void stq_gu_finish_swiglu(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* g_buf,
                          float* const* u_buf, float* const* ff);
/// For an expert whose down projection is STQ too: stq_gu_finish_swiglu with ff = g_buf, then the down projection's
/// stq_prep of ff into d_act, over the 128-row blocks [b0, b1) of the intermediate only. A block needs only its own gate
/// and up rows, and the values are those of the whole-expert calls.
void stq_gu_finish_prep_blocks(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* g_buf,
                               float* const* u_buf, Exl3Act* const* d_act, int b0, int b1);
/// out[t][r] = (down h[t])_r over the 128-row blocks that start in [r0, r1); the same contract as exl3_down_rows.
void stq_down_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt,
                   float* const* out, int r0, int r1);
/// Double-precision dense PAIR1 reference for arbitrary n_in, n_out (multiples of 128, no kExl3MaxN cap):
/// y[t * ld_y + r] = (H_128 (inner^T (H_128 (suh * x[t]))))_r * svh[r].
void stq_dense_ref_f64(int type, const uint8_t* w, const uint16_t* suh_f16, const uint16_t* svh_f16, int n_in,
                       int n_out, const float* x, int ld_x, int nt, float* y, int ld_y);
/// Dense PAIR1 product on CPU ISA `isa` for arbitrary n_in, n_out (multiples of 128, no kExl3MaxN cap): chunks n_in
/// in slices of at most kExl3MaxN so matrices wider than kExl3MaxN (such as K = 19968) match the SIMD path.
void stq_dense_rows_cpu(Exl3Isa isa, int type, const uint8_t* w, const uint16_t* suh_f16, const uint16_t* svh_f16,
                        int n_in, int n_out, const float* x, int ld_x, int nt, float* y, int ld_y);

/// Gate, up and SwiGLU of one expert blob: ff[t][r] = silu(g) * u over the 128-row blocks that start in [r0, r1);
/// x[t] is the token's n_embd floats.
void exl3_gu_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                  float* const* ff, int r0, int r1);
/// Raw pre-Hadamard gate and up rows over the 16-row tiles that start in [r0, r1), for finer pool splitting;
/// finish with exl3_gu_finish_swiglu once all tiles of the expert are done.
void exl3_gu_rows_raw(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                      float* const* g_out, float* const* u_out, int r0, int r1);
/// Same as exl3_gu_rows_raw / exl3_down_rows using caller-prepped Exl3Act arrays (avoids repeating exl3_prep per pool slice).
void exl3_gu_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* g_act,
                          const Exl3Act* const* u_act, int nt, float* const* g_out, float* const* u_out, int r0, int r1);
void exl3_down_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* d_act, int nt,
                            float* const* out, int r0, int r1);
void exl3_gu_finish_swiglu(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt,
                           float* const* g_buf, float* const* u_buf, float* const* ff);
/// out[t][r] = (down h[t])_r over the 128-row blocks that start in [r0, r1); h[t] is the token's n_ff floats.
void exl3_down_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt,
                    float* const* out, int r0, int r1);

namespace exl3_detail {
void rows_avx2(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1);
void rows_avx2_base(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1);
void rows_avx2_vnni(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1);
void rows_avx512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1);
// the same values as the plain C++ in exl3_cpu.cpp
void prep_avx2(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a);
void prep_stq_avx2(const float* x, const uint8_t* suh_f16, int b0, int b1, Exl3Act& a);
void finish_avx2(float* v, const uint8_t* svh_f16, int r0, int r1);
void prep_avx512(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a);
void finish_avx512(float* v, const uint8_t* svh_f16, int r0, int r1);
void prep_stq_neon(const float* x, const uint8_t* suh_f16, int b0, int b1, Exl3Act& a);
void prep_exl3_neon(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a);
void rows_neon(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1);
void finish_neon(float* v, const uint8_t* svh_f16, int r0, int r1);
// the PAIR1 rows (stq_rows), n the halfword count and window 16 / 18; the same floats as the scalar kernel
void stq_rows_avx2(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0,
                   int r1, int window = kStqPairWindow);
void stq_rows_avx2_vnni(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0,
                        int r1, int window = kStqPairWindow);
void stq_rows_avx512(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0,
                     int r1, int window = kStqPairWindow);
void stq_rows_neon(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0,
                   int r1, int window = kStqPairWindow);
}  // namespace exl3_detail

}  // namespace basalt::kernels::cpu
