// include/basalt/kernels/cpu/fitq_cpu.hpp - FITQ 2.0 trellis format (all 15 fq codes, plain8, int8row, packedrow)
// on the CPU: constants, binary blob layouts, scalar reference decoder, and SIMD dispatch declarations.
//
// Format spec: FORMAT.md (FITQ 2.0, container version 2, Apache-2.0).
// Every packed matrix [N, K] is stored output-major in .basalt packs: tiles [N/16, K/16, W] u32.
// Math: y = s_out * H_{rot_out}(s_row * unit * (inner(q) * H_{rot_in}(s_in * x))),
// where H_128 is the normalized Sylvester Hadamard transform (scale 1/sqrt(128)) and bit 1 of signs means -1.
// Decode activations use normative block-128 dynamic A8 (FP32 ties-to-even, 1e-8 floor) with factored-centre epilogue:
//   y_tilde[r] = (s_row[r] * unit) * (sum_b scale[b] * acc_{r,b} - c_eff * sum_b (scale[b] * sum_a[b]))
// where fq0p5..fq4p5 (q <= 57) use signed q directly (c_eff = centre), and fq5..fq6 / plain8 use q ^ 0x80
// (c_eff = centre - 128.0f; 0.0f for plain8).
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace basalt::kernels::cpu {

struct NativeFmt;

inline constexpr int kFitqTypeBase = 240;
inline constexpr int kFitqCodeCount = 15;
inline constexpr int kFitqPlain8 = 255;
inline constexpr int kFitqInt8Row = 256;
inline constexpr int kFitqRowBase = 260;
inline constexpr int kFitqHad = 128;
inline constexpr int kFitqMaxN = 8192;
inline constexpr int kFitqMaxTokens = 8;
inline constexpr uint32_t kFitqMatMagic = 0x4651324Du;   // "FQ2M" little-endian

inline constexpr uint32_t kFitqK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
inline constexpr uint32_t kFitqK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

// Code families matching FORMAT.md §2.1 / check_spec_20.py
inline constexpr int kFitqModeQ2 = 1;
inline constexpr int kFitqModeQ3 = 2;
inline constexpr int kFitqModeQ4 = 3;
inline constexpr int kFitqModeU4V8 = 16;
inline constexpr int kFitqModeV16Tern = 17;
inline constexpr int kFitqModeV16Lin = 19;

struct FitqCodeDesc {
    const char* name;
    int mode_id;
    int V;
    int L;
    int kS_c;
    int f_bits;
    int sc;
    int delta;
    int W;
    float centre;
    uint32_t default_unit_u32;
    bool xor_s8;   // true for fq5, fq5p5, fq6 (q can exceed 127)
};

inline constexpr FitqCodeDesc kFitqCodes[kFitqCodeCount] = {
    {"fq0p5",  kFitqModeV16Lin,  16, 32,  8, 0, 1, 0,  4,   1.5f, 0x3F40BFF2u, false},  // 240
    {"fq0p75", kFitqModeV16Tern, 16, 32, 12, 0, 1, 0,  6,   1.0f, 0x3FA43882u, false},  // 241
    {"fq1",    kFitqModeU4V8,     8, 32,  8, 0, 1, 0,  8,   7.5f, 0x3E56958Au, false},  // 242
    {"fq1p25", kFitqModeQ2,       8, 32, 10, 0, 1, 0, 10,  15.0f, 0x3E18AD25u, false},  // 243
    {"fq1p5",  kFitqModeQ2,       8, 32, 12, 0, 1, 0, 12,  15.0f, 0x3E19EED5u, false},  // 244
    {"fq1p75", kFitqModeQ2,       4, 32,  7, 0, 1, 0, 14,  15.0f, 0x3E24ED9Bu, false},  // 245
    {"fq2",    kFitqModeQ3,       4, 32,  8, 0, 1, 0, 16,  22.5f, 0x3E004030u, false},  // 246
    {"fq2p5",  kFitqModeQ3,       4, 32, 10, 0, 1, 0, 20,  22.5f, 0x3E05617Au, false},  // 247
    {"fq3",    kFitqModeQ2,       4, 32,  8, 1, 1, 8, 24,  19.0f, 0x3E18A01Cu, false},  // 248
    {"fq3p5",  kFitqModeQ2,       4, 24,  6, 2, 1, 4, 28,  21.0f, 0x3E14F4B8u, false},  // 249
    {"fq4",    kFitqModeQ3,       4, 32,  8, 2, 1, 4, 32,  28.5f, 0x3DF62ACFu, false},  // 250
    {"fq4p5",  kFitqModeQ3,       4, 32, 10, 2, 1, 4, 36,  28.5f, 0x3DFCE181u, false},  // 251
    {"fq5",    kFitqModeQ3,       4, 32,  8, 3, 4, 7, 40, 114.5f, 0x3D073D59u, true},   // 252
    {"fq5p5",  kFitqModeQ3,       4, 24,  6, 4, 3, 4, 44,  97.5f, 0x3D1DDC2Bu, true},   // 253
    {"fq6",    kFitqModeQ4,       4, 32,  8, 4, 3, 4, 48, 120.0f, 0x3D116618u, true},   // 254
};

inline constexpr bool fitq_supported(int type) noexcept {
    return type >= kFitqTypeBase && type < kFitqTypeBase + kFitqCodeCount;
}
inline constexpr bool fitq_dense_supported(int type) noexcept {
    return fitq_supported(type) || type == kFitqPlain8;
}
inline constexpr bool fitq_row_supported(int type) noexcept {
    return type >= kFitqRowBase && type < kFitqRowBase + kFitqCodeCount;
}
inline constexpr int fitq_code_index(int type) noexcept {
    return fitq_supported(type) ? (type - kFitqTypeBase) : -1;
}
inline constexpr int fitq_row_code_index(int type) noexcept {
    return fitq_row_supported(type) ? (type - kFitqRowBase) : -1;
}
inline constexpr const FitqCodeDesc& fitq_code_desc(int type) noexcept {
    return kFitqCodes[fitq_row_supported(type) ? (type - kFitqRowBase)
                                               : (fitq_supported(type) ? (type - kFitqTypeBase) : 0)];
}
inline constexpr float fitq_c_eff(int type) noexcept {
    if (type == kFitqPlain8) return 0.0f;
    const FitqCodeDesc& d = fitq_code_desc(type);
    return d.xor_s8 ? (d.centre - 128.0f) : d.centre;
}
inline float fitq_default_unit(int type) noexcept {
    if (type == kFitqPlain8) return 1.0f;
    const uint32_t b = fitq_code_desc(type).default_unit_u32;
    float f = 0.0f;
    std::memcpy(&f, &b, 4);
    return f;
}
inline constexpr size_t fitq_align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }
inline constexpr size_t fitq_sign_bytes(int64_t n) noexcept {
    return fitq_align16((size_t) ((n + 31) / 32) * 4u);
}

/// Bytes of a packed matrix's output-major streams (or plain8 uint8 codes).
inline constexpr size_t fitq_matrix_bytes(int type, int64_t n_in, int64_t n_out) noexcept {
    if (type == kFitqPlain8) return (size_t) n_in * (size_t) n_out;
    if (!fitq_supported(type)) return 0;
    return (size_t) (n_out / 16) * (size_t) (n_in / 16) * (size_t) kFitqCodes[type - kFitqTypeBase].W * 4u;
}
/// Exact average bytes per row of a packed matrix (for n_in % 64 == 0) or plain8 matrix.
inline constexpr size_t fitq_row_bytes(int type, int64_t n_in) noexcept {
    if (type == kFitqPlain8) return n_in > 0 ? (size_t) n_in : 0u;
    if (!fitq_supported(type) || n_in <= 0 || n_in % 64 != 0) return 0u;
    return ((size_t) n_in / 64u) * (size_t) kFitqCodes[type - kFitqTypeBase].W;
}
/// Bytes of one packedrow Engram row of 256 values: 2B F16 scale + 4*W bytes of streams.
inline constexpr size_t fitq_engram_row_bytes(int row_type) noexcept {
    if (!fitq_row_supported(row_type)) return 0;
    return 2u + (size_t) kFitqCodes[row_type - kFitqRowBase].W * 4u;
}

/// 32-byte header at the start of every dense FITQ2 matrix blob (types 240..255).
struct FitqMatHeader {
    uint32_t magic;      // kFitqMatMagic
    uint16_t rot_in;     // 1 or 128
    uint16_t rot_out;    // 1 or 128
    uint32_t unit_bits;  // IEEE-754 float bits of unit (1.0f for plain8)
    uint32_t groups;     // 1 for normal linear; >1 for block-diagonal grouped output projections
    uint32_t n_out;      // total output rows
    uint32_t n_in;       // input width per group
    uint32_t reserved[2];
};
static_assert(sizeof(FitqMatHeader) == 32, "FitqMatHeader must be 32 bytes");

inline constexpr size_t fitq_dense_srow_off(int type, int64_t n_in, int64_t n_out) noexcept {
    return sizeof(FitqMatHeader) + fitq_align16(fitq_matrix_bytes(type, n_in, n_out));
}
inline constexpr size_t fitq_dense_sign_in_off(int type, int64_t n_in, int64_t n_out) noexcept {
    return fitq_dense_srow_off(type, n_in, n_out) + fitq_align16((size_t) n_out * 4u);
}
inline constexpr size_t fitq_dense_sign_out_off(int type, int64_t n_in, int64_t n_out, int rot_in) noexcept {
    return fitq_dense_sign_in_off(type, n_in, n_out) + (rot_in > 1 ? fitq_sign_bytes(n_in) : 0u);
}
inline constexpr size_t fitq_dense_blob_bytes(int type, int64_t n_in, int64_t n_out, int rot_in, int rot_out) noexcept {
    return fitq_dense_sign_out_off(type, n_in, n_out, rot_in) + (rot_out > 1 ? fitq_sign_bytes(n_out) : 0u);
}

/// Fixed-size 16B-aligned tail of every FITQ2 routed expert blob (independent of gu_type / d_type).
inline constexpr size_t fitq_expert_tail_bytes(int64_t n_embd, int64_t n_ff) noexcept {
    return fitq_align16((size_t) (2 * n_ff) * 4u)    // gu_s_row
         + fitq_align16((size_t) n_embd * 4u)        // dn_s_row
         + fitq_sign_bytes(n_embd)                   // gu_sign_in
         + fitq_sign_bytes(2 * n_ff)                 // gu_sign_out
         + fitq_sign_bytes(n_ff)                     // dn_sign_in
         + fitq_sign_bytes(n_embd)                   // dn_sign_out
         + 16u;                                      // float units[4] = {unit_gu, unit_d, 0, 0}
}
inline constexpr size_t fitq_expert_blob_bytes(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    return fitq_matrix_bytes(gu_type, n_embd, 2 * n_ff) + fitq_matrix_bytes(d_type, n_ff, n_embd)
         + fitq_expert_tail_bytes(n_embd, n_ff);
}

/// Pointers inside a FITQ2 expert blob's fixed tail.
struct FitqExpertTail {
    const float* gu_s_row;
    const float* dn_s_row;
    const uint32_t* gu_sign_in;
    const uint32_t* gu_sign_out;
    const uint32_t* dn_sign_in;
    const uint32_t* dn_sign_out;
    float unit_gu;
    float unit_d;
};
inline FitqExpertTail fitq_expert_tail(const uint8_t* tail, int64_t n_embd, int64_t n_ff) noexcept {
    FitqExpertTail t{};
    size_t off = 0;
    t.gu_s_row = reinterpret_cast<const float*>(tail + off);
    off += fitq_align16((size_t) (2 * n_ff) * 4u);
    t.dn_s_row = reinterpret_cast<const float*>(tail + off);
    off += fitq_align16((size_t) n_embd * 4u);
    t.gu_sign_in = reinterpret_cast<const uint32_t*>(tail + off);
    off += fitq_sign_bytes(n_embd);
    t.gu_sign_out = reinterpret_cast<const uint32_t*>(tail + off);
    off += fitq_sign_bytes(2 * n_ff);
    t.dn_sign_in = reinterpret_cast<const uint32_t*>(tail + off);
    off += fitq_sign_bytes(n_ff);
    t.dn_sign_out = reinterpret_cast<const uint32_t*>(tail + off);
    off += fitq_sign_bytes(n_embd);
    const float* units = reinterpret_cast<const float*>(tail + off);
    t.unit_gu = units[0];
    t.unit_d = units[1];
    return t;
}

/// One activation row prepared for FITQ 2.0 (H_128(sign_in * x) quantized to block-128 dynamic A8).
struct FitqAct {
    alignas(64) int8_t a[kFitqMaxN];
    alignas(64) float scale[kFitqMaxN / kFitqHad];
    alignas(64) int32_t sum_a[kFitqMaxN / kFitqHad];
    float bias_term = 0.0f;
    const uint32_t* sign_ptr = nullptr;
    uint64_t sign_hash = 0;
};

/// Decodes one 256-value ring (16x16 tile or 256-wide Engram row) to unsigned q[256] in [0..240].
void fitq_decode_ring_256(int type, const uint32_t* w, uint8_t q[256]) noexcept;
/// Decodes one 256-value ring to signed int8 (XOR 0x80 for fq5/fq5p5/fq6).
void fitq_decode_ring_s8_256(int type, const uint32_t* w, int8_t qs[256]) noexcept;
/// Decodes one FITQ 2.0 packedrow Engram row (2B F16 scale + 4*W B streams) to 256 floats.
void fitq_engram_row_f32(int row_type, float unit, const uint8_t* row, float* out) noexcept;

/// Dequantizes an output-major FITQ2 matrix [n_out, n_in] to rotated float32 W_tilde[r * n_in + c].
void fitq_dequant_tilde_f32(int type, const uint8_t* w, const float* s_row, float unit, int n_in, int n_out, float* out);
/// Double-precision reference: y[t * ld_y + r] = (W * x[t])_r with W = diag(s_out) H W_tilde H diag(s_in).
void fitq_dense_ref_f64(int type, const uint8_t* w, const float* s_row, float unit, const uint32_t* sign_in,
                        const uint32_t* sign_out, int rot_in, int rot_out, int n_in, int n_out, const float* x,
                        int ld_x, int nt, float* y, int ld_y);

/// Prepares x[0..n) into FitqAct (if sign_in != nullptr, applies sign_in and H_128 first, then block-128 A8).
void fitq_prep(Exl3Isa isa, const float* x, const uint32_t* sign_in, int n, FitqAct& a);
void fitq_prep_blocks(Exl3Isa isa, const float* x, const uint32_t* sign_in, int b0, int b1, FitqAct& a);
void fitq_finalize_bias(FitqAct& a, int n) noexcept;
/// Inner product + factored-centre epilogue + s_row * unit for rows [r0, r1) (multiples of 16).
void fitq_rows(Exl3Isa isa, int type, const uint8_t* w, const float* s_row, float unit, int n_in,
               const FitqAct* const* a, int nt, float* const* out, int r0, int r1);
/// Output unrotation in place over rows [r0, r1) (multiples of 128): v = sign_out * H_128(v).
void fitq_finish(Exl3Isa isa, float* v, const uint32_t* sign_out, int r0, int r1);

/// Expert blob helpers matching exl3_* / stq_* signatures for ExpertPool and native_expert.cpp.
void fitq_gu_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                  float* const* ff, int r0, int r1);
void fitq_gu_rows_raw(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                      float* const* g_out, float* const* u_out, int r0, int r1);
void fitq_gu_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const FitqAct* const* act, int nt,
                          float* const* g_out, float* const* u_out, int r0, int r1);
void fitq_gu_rows_prepped_one(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const FitqAct* const* act, int nt,
                              float* const* out, int r0, int r1, bool up);
void fitq_gu_finish_swiglu(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* g_buf,
                           float* const* u_buf, float* const* ff);
void fitq_gu_finish_prep_blocks(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* g_buf,
                                float* const* u_buf, FitqAct* const* d_act, int b0, int b1);
void fitq_down_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt,
                    float* const* out, int r0, int r1);
void fitq_down_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const FitqAct* const* d_act, int nt,
                            float* const* out, int r0, int r1);
void fitq_down_rows_prepped_raw(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const FitqAct* const* d_act,
                                int nt, float* const* out, int r0, int r1);
void fitq_down_finish_blocks(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* out, int b0,
                             int b1);

/// Reference/SIMD dense product for arbitrary n_in, n_out (multiples of 128).
void fitq_dense_rows_cpu(Exl3Isa isa, const FitqMatHeader& hdr, int type, const uint8_t* blob, const float* x,
                         int ld_x, int nt, float* y, int ld_y);

namespace fitq_detail {
void prep_blocks_avx2(const float* x, const uint32_t* sign_in, int b0, int b1, FitqAct& a);
void rows_avx2(int type, const uint8_t* w, const float* s_row, float unit, int n_in, const FitqAct* const* a, int nt,
               float* const* out, int r0, int r1);
void finish_avx2(float* v, const uint32_t* sign_out, int r0, int r1);
void prep_blocks_avx512(const float* x, const uint32_t* sign_in, int b0, int b1, FitqAct& a);
void rows_avx512(int type, const uint8_t* w, const float* s_row, float unit, int n_in, const FitqAct* const* a, int nt,
                 float* const* out, int r0, int r1);
void finish_avx512(float* v, const uint32_t* sign_out, int r0, int r1);
void prep_blocks_neon(const float* x, const uint32_t* sign_in, int b0, int b1, FitqAct& a);
void rows_neon(int type, const uint8_t* w, const float* s_row, float unit, int n_in, const FitqAct* const* a, int nt,
               float* const* out, int r0, int r1);
void finish_neon(float* v, const uint32_t* sign_out, int r0, int r1);
}  // namespace fitq_detail

}  // namespace basalt::kernels::cpu
