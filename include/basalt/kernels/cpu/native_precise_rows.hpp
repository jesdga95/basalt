// include/basalt/kernels/cpu/native_precise_rows.hpp - the pinned CPU side of the routed-expert decode path.
//
// A gateless MXFP4 expert (Mistral-5) runs on the CPU through these two entry points when its NativeFmt carries
// act_precise (native_fmt_gateless sets it): the activation quantizer forms the same Q8_0 blocks the card's precise
// q8_1 quantizer forms (same scale bits and codes; Q8_0 has no sum field and the MXFP4 dot never reads one), and the
// row products reproduce the card's row_dot_multi<39> + warp_sum bit for bit - the same calls in the same lane order,
// each one fused into the lane's fma chain, then the xor butterfly.  Everything is spelled with the pinned
// primitives of basalt/kernels/native_precise.hpp, so the translation units must carry no fast-math.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

/// x (n floats, n a multiple of 32) -> n/32 Q8_0 blocks (34 bytes: the fp16 scale bits, then 32 int8 codes), the
/// canonical quantization of basalt/kernels/native_precise.hpp.
void quantize_q8_0_precise(const float* x, void* dst, int64_t n);

/// AVX-512 form of the same canonical quantization.  The scalar entry point above remains the fallback and oracle.
void quantize_q8_0_precise_avx512(const float* x, void* dst, int64_t n);

/// In-place pinned squared ReLU, with a scalar tail.  The AVX-512 form is bitwise the scalar relu2_pinned.
void relu2_pinned_avx512(float* x, int n, float cap);

/// out[t][r] = row_r . act[t] for rows [r0, r1), n values per row (a multiple of 32), nt tokens.  `w` holds the
/// block_mxfp4 rows at row_bytes each; `act[t]` holds the token's block_q8_0 blocks.  Bitwise the card's grouped
/// MXFP4 row dot (row_dot_multi<39> with warp_sum), so a precise CPU expert's output equals the GPU's.
void native_mxfp4_rows_precise(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                               float* const* out, int r0, int r1);

/// The AVX-512 (VNNI + VBMI) version of the same, bitwise identical to the scalar one: n a multiple of 256 and at
/// most 4096.  Defined in native_precise_rows_avx512.cpp, which the ARM64 build drops; call only behind
/// cpu_avx512_ok().  The scalar entry point remains the fallback and the bitwise reference for it.
void native_mxfp4_rows_precise_avx512(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                                      float* const* out, int r0, int r1);

}  // namespace basalt::kernels::cpu
