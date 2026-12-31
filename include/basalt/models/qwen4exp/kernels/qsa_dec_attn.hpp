// include/basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp - decode attention over the selected cells for the rows of a verify or
// batch window.
//
// FP16 pools, and reference-compatible 12-head INT8/NVFP4 paths, keep the arithmetic of qsa_decode_attn_batch bit for
// bit: one block per (64-cell chunk, KV head, query) stages K and V in shared memory with asynchronous copies and
// reads the query heads into registers.
//
// Eight-head INT8 and NVFP4 verify/batch pools run on tensor cores (fp16 operands, fp32 accumulation, not
// qsa_decode_attn_batch's bits): a row's selection splits into 128-entry spans, each one chunk of the merge, and a
// block takes the rows of one sequence that select their whole prefix together, sharing the staged tiles. A row's
// result depends only on the row, so it is the same bits at any window width and beside any other rows.
//
// Wide single-row draft windows (INT8, or NVFP4 when draft_window is true) run on tensor cores in 64-cell online
// softmax tiles grouped into chunks of up to 256 cells, merged in four chunk groups. Query/probability rounding and
// reduction order differ from the reference and verify paths; the draft only proposes tokens.
//
// The merge walks only the chunks the query's width reaches, can un-rotate rotated outputs by the normalized
// 256-point Hadamard, and can apply the sigmoid gate with native_qsa_gate_apply's arithmetic.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace basalt::kernels {

/// Supports FP16, INT8 and NVFP4 pools. Use qsa_decode_attn_batch for hybrid pools.
bool qsa_dec_attn_supported(const QsaAttnPools& pools, const QsaShapes& s);

/// qsa_decode_attn_batch's contract and scratch (qsa_decode_attn_scratch_floats(cap, s) floats per query).
/// K and V pool bases must be 16-byte aligned for the asynchronous row copies; q and scratch must be 16-byte aligned
/// for vectorized loads/stores. Selected logical cell IDs in ids[0..width) must be nonnegative with 0 <= width <= cap
/// (masked cells are represented by negative entries in pools.page_table).
/// q_full / attn_gated non-null: also attn_gated = attn * sigmoid(gate half of q_full) per head.
/// xq non-null (with the gated rows): the merge also writes the gated rows' q8_1 blocks (native_quantize_q8_1's).
/// merge_after non-null: a cudaEvent_t the merge also waits for (the gate half of q_full written on another stream).
/// rotate_out: the pools hold rotated K/V (nvfp4), so the merge turns each head's output back by the
/// normalized 256-point Hadamard before the gate (the gate is a function of the un-rotated value).
/// draft_window: caller is the MTP draft layer; opts wide single-row NVFP4 calls into the tensor-core draft kernel.
void qsa_dec_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                  const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                  const float* q_full = nullptr, float* attn_gated = nullptr, void* xq = nullptr,
                  void* merge_after = nullptr, bool rotate_out = false, bool draft_window = false);

}  // namespace basalt::kernels
