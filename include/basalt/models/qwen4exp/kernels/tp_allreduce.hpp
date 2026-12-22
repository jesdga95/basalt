#pragma once
// include/basalt/models/qwen4exp/kernels/tp_allreduce.hpp - Qwen4 TP=2 kernel declarations.
//
// The model-agnostic TP=2 sync, all-reduce, sliced prompt all-reduce and distributed LM-head primitives live in
// include/basalt/kernels/tp_allreduce.hpp; this header re-exports them and adds the Qwen4-specific int8 bit-plane
// head row gather and DFlash 2 top-k push/merge kernels.
#include "basalt/kernels/tp_allreduce.hpp"

namespace basalt::kernels {

/// Maximum verify window width on Qwen4's distributed head top-k path (bounded by the shared head inbox).
inline constexpr int kQwenHeadKeepMaxT = 16;
static_assert(kQwenHeadKeepMaxT <= TpSync::kHeadMaxT, "Qwen4 head keep width exceeds shared head inbox");

/// One-time P2P gather of `n_rows` listed int8 bit-plane head rows (`row_ids[0..n_rows)`) into contiguous `dst_planes`/`dst_scales`.
void tp_gather_i8_rows(const uint8_t* src_planes, const float* src_scales, const int32_t* row_ids,
                       int n_rows, int hidden, uint8_t* dst_planes, float* dst_scales, void* stream);

/// Rank 1 DFlash 2 head_topk push: remaps local row indices through `row_ids` and pushes top-k pairs via P2P.
void tp_dflash2_push_lp(const float* local_lp, const int32_t* row_ids, float* peer_lp,
                        int columns, int block, int per, int stride, int top_k, const TpSync& sync, void* stream);

/// Rank 0 DFlash 2 head_topk merge: waits for Rank 1's push and merges both sorted top-k lists in-place into `lp`.
void tp_dflash2_merge_lp(float* lp, const float* r1_lp,
                         int columns, int block, int per, int stride, int top_k, const TpSync& sync, void* stream);

}  // namespace basalt::kernels
