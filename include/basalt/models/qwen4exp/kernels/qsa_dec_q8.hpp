// include/basalt/models/qwen4exp/kernels/qsa_dec_q8.hpp - exact two-pass INT8-g32 decode QSA block selection.
//
// In decode (solo windows and multi-slot segmented batch windows), qsa_block_scores reads raw FP32 idx_pooled
// (512 B per 4-cell block) on every verify step, followed by a 4-pass radix select over all n_bid + 1 blocks.
// Here each committed block b < synced keeps a compact 144-byte quantized companion (128 B int8 codes in four
// 32-element groups, 8 B four fp16 scales, 4 B residual L2 norm upper bound rnorm, 4 B quantized key L2 norm
// upper bound knorm):
//
//   1. Quantize:  k_hat[32g + j] = clamp(round(k / s_g), -127, 127) * s_g,
//                 rnorm >= ||k - k_hat||_2, knorm >= ||k_hat||_2 (double, rounded up).
//   2. Pass 1:    Per head h and block b, dot_hat = <q_h, k_hat_b>,
//                 eps_h = (rnorm + kAcc * knorm) * Q_h + kAbs   (Q_h >= ||q_h||_2, rounded up),
//                 L_b = sum_h max(0, dot_hat - eps_h) * (1 - kSumErr),
//                 U_b = sum_h max(0, dot_hat + eps_h) * (1 + kSumErr).
//                 Exact enclosure: L_b <= S_ref(b) <= U_b.
//                 Only blocks with U_b >= F (a strided-sample lower-bound floor verified by cell count >= width)
//                 are emitted to a small per-query candidate buffer; tail blocks b >= min(synced, pos / 4)
//                 (at most the uncommitted speculative window plus dead) are scored in exact FP32 inline.
//   3. Pass 2:    Finds exact weighted thresholds [L_k, U_k] over the candidates, rescores ONLY uncertain blocks
//                 (U_b >= L_k && L_b <= U_k) in exact bit-for-bit FP32 block_scores_kernel arithmetic, and emits
//                 the exact same ascending cell IDs as qsa_block_scores + qsa_block_topk (including tie-breaking).
//
// Any query that cannot be settled (short context < kQsaDecQ8MinActiveBlocks, non-finite norm/score, candidate
// overflow, or > 1024 tied blocks at the threshold) falls back to exact FP32 scoring + block_topk seamlessly.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

#include <cstdint>

namespace basalt::kernels {

constexpr int64_t kQsaDecQ8RowBytes = 144;            ///< 128 B int8 codes + 8 B 4x fp16 scales + 4 B rnorm + 4 B knorm
constexpr int64_t kQsaDecQ8MinPages = 4096;           ///< allocate idx_q8 only when context >= 16,384 cells
constexpr int64_t kQsaDecQ8MinActiveBlocks = 4096;    ///< activate two-pass scan once >= 4,096 committed blocks exist
constexpr int kQsaDecQ8SampleM = 2048;                ///< strided blocks sampled per query to choose floor F
constexpr int kQsaDecQ8CandCap = 6144;                ///< per-query candidate list capacity (fallback on overflow)
constexpr int64_t kQsaDecQ8SyncStride = 64;           ///< batch incremental decode sync every 64 committed blocks (256 toks)

/// Per-query scratch size (4 KiB aligned): 64 B header + kQsaDecQ8CandCap * (int32 blk + float L + float U).
constexpr uint64_t kQsaDecQ8QueryBytes = ((64u + (uint64_t) kQsaDecQ8CandCap * 12u) + 4095u) & ~uint64_t(4095u);
constexpr uint64_t qsa_dec_q8_query_bytes() { return kQsaDecQ8QueryBytes; }

/// Total scratch bytes for up to `nq` queries in a decode window (0 when geometry or context does not use idx_q8).
constexpr uint64_t qsa_dec_q8_scratch_bytes(int64_t nq, int64_t max_blocks, const QsaShapes& s) {
    if (nq <= 0 || max_blocks < kQsaDecQ8MinPages || s.idx_dim != 128 || s.idx_n_head != 4 || s.idx_block != 4 ||
        s.page_size != 4)
        return 0;
    return (uint64_t) nq * qsa_dec_q8_query_bytes();
}

/// True when the geometry and capacity support the INT8-g32 decode indexer companion.
constexpr bool qsa_dec_q8_supported(const QsaShapes& s, int64_t pages) {
    return pages >= kQsaDecQ8MinPages && s.idx_dim == 128 && s.idx_n_head == 4 && s.idx_block == 4 && s.page_size == 4;
}

/// Quantize FP32 pooled blocks [b0, b1) into compact 144-byte INT8-g32 rows and publish `new_synced` to `*synced_dev`
/// (if non-null). `pooled_stride` is in floats; `q8_stride` is in bytes (144 contiguous, or 144 * layers interleaved).
void qsa_idx_q8_quantize_range(const float* pooled, int64_t pooled_stride, uint8_t* q8, int64_t q8_stride,
                               int64_t b0, int64_t b1, int32_t* synced_dev, int32_t new_synced, void* stream);

/// Publish a clamped synced block watermark to `*synced_dev` on `stream` (used on rewind/unmap/share-prefix).
void qsa_idx_q8_set_synced(int32_t* synced_dev, int32_t val, void* stream);

/// Solo decode exact two-pass block selection: replaces qsa_block_scores + qsa_block_topk with bit-identical `ids`.
/// `q8_scratch` must hold at least `nq * qsa_dec_q8_query_bytes()` bytes; `scores` (`nq * max_blocks` floats) is
/// used only on short contexts (< kQsaDecQ8MinActiveBlocks) or adversarial fallback. Capturable.
void qsa_select_dec_q8_solo(const float* pooled, int64_t pooled_stride, const uint8_t* q8, int64_t q8_stride,
                            const int32_t* synced_dev, const float* dead, const float* q_idx, const int32_t* steps,
                            int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s,
                            float* scores, void* q8_scratch, int32_t* ids, void* stream);

/// Multi-slot segmented batch decode exact two-pass block selection: replaces qsa_block_scores_seg + qsa_block_topk
/// with bit-identical `ids`. Slots with null `idx_q8` or < kQsaDecQ8MinActiveBlocks committed blocks smoothly take
/// the exact FP32 path inside the same batch window. Capturable.
void qsa_select_dec_q8_seg(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, int64_t cap, const QsaShapes& s,
                           float* scores, void* q8_scratch, int32_t* ids, void* stream);

}  // namespace basalt::kernels
