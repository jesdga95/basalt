// include/basalt/kernels/fitq_vhead.hpp - in-place hi3+lo5 bit-plane two-stage verify head for FITQ_PLAIN8.
//
// Repacks a FITQ_PLAIN8 dense blob's uint8 weight payload in place (0 extra weight VRAM) into per-16-row-band
// hi3 (top 3 bits, 37.5% BW) and lo5 (low 5 bits, 62.5% BW) bit planes matching fitq_plain8_dec_kernel's m16n8k32
// layout. Screening reads only hi3; surviving rows are rescored from hi3+lo5 bitwise-identically to
// fitq_dense_gemm(kFitqPlain8). FitqMatHeader, s_row, sign_in and sign_out remain untouched.
#pragma once

#include "basalt/kernels/cpu/fitq_cpu.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Widest column count fitq_plain8_vhead accepts in a single call.
constexpr int kFitqVheadMaxCols = 16;

/// True when a FITQ_PLAIN8 dense blob can be packed in place and run via fitq_plain8_vhead / fitq_plain8_vexact.
bool fitq_plain8_vhead_supported(const cpu::FitqMatHeader& hdr, int n_in, int n_out, int ncols);

/// Shared scratch bytes for fitq_plain8_vhead (zeroed once before first use; each call leaves it zeroed).
size_t fitq_plain8_vhead_scratch_bytes();

/// In-place bit-plane repack of a FITQ_PLAIN8 blob's weight payload ([32 .. 32 + n_in * n_out)) into per-band
/// hi3+lo5. Leaves FitqMatHeader, s_row, sign_in and sign_out untouched. Zero extra weight VRAM.
void fitq_plain8_vpack(void* blob, const cpu::FitqMatHeader& hdr, int n_in, int64_t n_out, void* stream);

/// Two-stage verify head on an in-place packed FITQ_PLAIN8 blob: quantizes x into act_scratch
/// (fitq_dense_scratch_bytes), screens all rows via hi3 (37.5% BW), and rescores top candidates
/// bitwise-identically to fitq_dense_gemm(kFitqPlain8).
/// `col_from` (optional device int): columns `< *col_from` are discarded (keep approximate scores);
/// if `*col_from >= ncols`, nothing is written and `vhead_scratch` stays cleared.
void fitq_plain8_vhead(const cpu::FitqMatHeader& hdr, const void* blob, const float* x, float* y, int n_in, int n_out,
                       int ncols, void* act_scratch, void* vhead_scratch, void* stream,
                       const int* col_from = nullptr);

/// Exact full-vocab GEMM on an in-place packed FITQ_PLAIN8 blob (bitwise-identical to fitq_dense_gemm(kFitqPlain8)).
void fitq_plain8_vexact(const cpu::FitqMatHeader& hdr, const void* blob, const float* x, float* y, int n_in, int n_out,
                        int ncols, void* act_scratch, void* stream);

/// Exact full-vocab GEMM reusing an already-quantized FitqActBuf in `act_scratch` (for lazy ensure_exact_head).
void fitq_plain8_vexact_from_act(const cpu::FitqMatHeader& hdr, const void* blob, const void* act_scratch, float* y,
                                 int n_in, int n_out, int ncols, void* stream);

}  // namespace basalt::kernels
