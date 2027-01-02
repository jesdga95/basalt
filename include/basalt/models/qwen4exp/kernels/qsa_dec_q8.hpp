// include/basalt/models/qwen4exp/kernels/qsa_dec_q8.hpp - exact two-pass INT8-g16 decode QSA block selection.
//
// Each committed block b < synced keeps a 160-byte quantized companion (128 B signed INT8 codes across eight
// 16-element groups + 16 B eight fp16 scales + 4 B precomputed effective error bound rn_eff + 12 B pad).
// Stage 1 samples 2048 blocks to pick a conservative lower-bound floor F; Stage 2 streams 160 B rows with exact
// IEEE-754 directed-rounding intervals L_b <= S_ref(b) <= U_b (inline FP32 for uncommitted complete blocks); Stage 3
// narrows uncertain blocks via 2-pass bf16 bounds, rescores only uncertain blocks in exact FP32, and emits the
// bit-identical ascending cell IDs of qsa_block_scores + qsa_block_topk (with automatic exact FP32 fallback).
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

#include <cstdint>

namespace basalt::kernels {

constexpr int64_t kQsaDecQ8RowBytes = 160;            ///< 128 B INT8-g16 + 16 B 8x fp16 scales + 4 B rn_eff + 12 B pad
constexpr int64_t kQsaDecQ8ChunkBlocks = 64;          ///< blocks per contiguous per-layer chunk when interleaved (10 KiB)
constexpr int64_t kQsaDecQ8MinPages = 16384;          ///< allocate idx_q8 when max context >= 65,536 cells
constexpr int64_t kQsaDecQ8MinActiveBlocks = 8192;    ///< floor activation & sync threshold (>= 32,768 committed cells; raised by Roofline)
constexpr int kQsaDecQ8SampleM = 2048;                ///< strided blocks sampled per query to choose floor F
constexpr int kQsaDecQ8CandCap = 16384;               ///< per-query candidate list capacity (fallback on overflow)
constexpr int64_t kQsaDecQ8SyncStride = 64;           ///< batch incremental decode sync every 64 committed blocks

/// Per-query scratch size (4 KiB aligned): 128 B header + CandCap * (int32 blk + float L + float U + uint16 unc_idx).
constexpr uint64_t kQsaDecQ8QueryBytes = ((128u + (uint64_t) kQsaDecQ8CandCap * 14u) + 4095u) & ~uint64_t(4095u);
constexpr uint64_t qsa_dec_q8_query_bytes() { return kQsaDecQ8QueryBytes; }

constexpr bool qsa_dec_q8_supported(const QsaShapes& s, int64_t pages) {
    return pages >= kQsaDecQ8MinPages && s.idx_dim == 128 && s.idx_n_head == 4 && s.idx_block == 4 && s.page_size == 4;
}

constexpr uint64_t qsa_dec_q8_scratch_bytes(int64_t nq, int64_t max_blocks, const QsaShapes& s) {
    return (nq > 0 && qsa_dec_q8_supported(s, max_blocks)) ? (uint64_t) nq * qsa_dec_q8_query_bytes() : 0;
}

/// Driver-derived Roofline minimum committed blocks before the two-pass INT8-g16 path beats FP32 on `dev` for `nq`.
int64_t qsa_dec_q8_min_active_blocks(int dev, int nq);

/// Quantize FP32 pooled blocks [b0, b1) into 160 B INT8-g16 rows and publish `new_synced` to `*synced_dev`.
void qsa_idx_q8_quantize_range(const float* pooled, int64_t pooled_stride, uint8_t* q8, int64_t q8_stride,
                               int64_t b0, int64_t b1, int32_t* synced_dev, int32_t new_synced, void* stream);

/// Publish a clamped synced block watermark to `*synced_dev` on `stream`.
void qsa_idx_q8_set_synced(int32_t* synced_dev, int32_t val, void* stream);

/// Solo decode exact two-pass block selection (bit-identical to qsa_block_scores + qsa_block_topk; capturable).
void qsa_select_dec_q8_solo(const float* pooled, int64_t pooled_stride, const uint8_t* q8, int64_t q8_stride,
                            const int32_t* synced_dev, const float* dead, const float* q_idx, const int32_t* steps,
                            int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s,
                            float* scores, void* q8_scratch, int32_t* ids, void* stream);

/// Multi-slot segmented batch decode exact two-pass block selection (capturable).
void qsa_select_dec_q8_seg(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, int64_t cap, const QsaShapes& s,
                           float* scores, void* q8_scratch, int32_t* ids, void* stream);

}  // namespace basalt::kernels
