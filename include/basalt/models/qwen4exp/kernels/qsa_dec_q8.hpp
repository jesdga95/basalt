// include/basalt/models/qwen4exp/kernels/qsa_dec_q8.hpp - exact two-pass INT8-g16 decode QSA block selection.
//
// In decode (solo windows and multi-slot segmented batch windows), qsa_block_scores reads raw FP32 idx_pooled
// (512 B per 4-cell block) on every verify step, followed by a 4-pass radix select over all n_bid + 1 blocks.
// Here each committed block b < synced keeps a compact 160-byte (5 exact 32-byte sectors) quantized companion:
// 128 B signed INT8 codes [-127, 127] across eight 16-element groups + 16 B eight fp16 scales + 4 B precomputed
// effective error bound rn_eff (plus 12 B zero padding for 32-byte sector alignment across interleaved layers):
//
//   1. Quantize:  k_hat[16g + j] = clamp(round(k / s_g), -127, 127) * s_g,
//                 rnorm >= ||k - k_hat||_2, knorm >= ||k_hat||_2 (double, rounded up),
//                 rn_eff = fmaf_ru(kAccFactor, knorm, rnorm).
//   2. Pass 1:    Shared-query strided sample over 2048 blocks chooses lower-bound floor F (~4-sigma binomial
//                 margin, 2-pass bf16 floor). All SMs then stream the 160 B quantized rows (3.2x bandwidth cut,
//                 64-block chunked per-layer interleaving, 8-deep cp.async, 3-shuffle fast-reject) with exact
//                 IEEE-754 directed-rounding enclosure L_b <= S_ref(b) <= U_b, emitting only candidates with
//                 U_b >= F via per-warp shared-memory coalescing. Uncommitted tail blocks
//                 b >= min(synced, pos / 4) (plus dead) are scored in exact FP32 inline.
//   3. Pass 2:    256-thread fused 2-pass bf16 radix select computes conservative thresholds [L_k, U_k] over
//                 the candidates in L2, rescores ONLY uncertain blocks (U_b >= L_k && L_b <= U_k) in exact
//                 bit-for-bit FP32 across all SMs, and a 512-thread register-cached exact radix select + 10-sync
//                 warp-shuffle bitonic sort emits the exact same ascending cell IDs as qsa_block_scores +
//                 qsa_block_topk (including ties).
//
// Any query below the device L2-aware activation threshold or hitting a non-finite norm/score, candidate overflow,
// or > 1024 tied blocks at the threshold falls back seamlessly to exact multi-CTA FP32 scoring + block_topk.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

#include <cstdint>

namespace basalt::kernels {

constexpr int64_t kQsaDecQ8RowBytes = 160;            ///< 128 B INT8-g16 + 16 B 8x fp16 scales + 4 B rn_eff + 12 B pad
constexpr int64_t kQsaDecQ8ChunkBlocks = 64;          ///< blocks per contiguous per-layer chunk when interleaved (10 KiB)
constexpr int64_t kQsaDecQ8MinPages = 16384;          ///< allocate idx_q8 when max context >= 65,536 cells
constexpr int64_t kQsaDecQ8MinActiveBlocks = 8192;    ///< floor activation & sync threshold (>= 32,768 committed cells)
constexpr int kQsaDecQ8SampleM = 2048;                ///< strided blocks sampled per query to choose floor F
constexpr int kQsaDecQ8CandCap = 16384;               ///< per-query candidate list capacity (fallback on overflow)
constexpr int64_t kQsaDecQ8SyncStride = 64;           ///< batch incremental decode sync every 64 committed blocks (256 toks)

/// Per-query scratch size (4 KiB aligned): 128 B header + CandCap * (int32 blk + float L + float U + uint16 unc_idx).
/// The 2048-word sample buffer aliases `cand_blk[0..2048)` during Stage 1 before Stage 2 populates candidates.
constexpr uint64_t kQsaDecQ8QueryBytes = ((128u + (uint64_t) kQsaDecQ8CandCap * 14u) + 4095u) & ~uint64_t(4095u);
constexpr uint64_t qsa_dec_q8_query_bytes() { return kQsaDecQ8QueryBytes; }

/// Total scratch bytes for up to `nq` queries in a decode window (0 when geometry or context does not use idx_q8).
constexpr uint64_t qsa_dec_q8_scratch_bytes(int64_t nq, int64_t max_blocks, const QsaShapes& s) {
    if (nq <= 0 || max_blocks < kQsaDecQ8MinPages || s.idx_dim != 128 || s.idx_n_head != 4 || s.idx_block != 4 ||
        s.page_size != 4)
        return 0;
    return (uint64_t) nq * qsa_dec_q8_query_bytes();
}

/// True when the geometry and capacity support the compact quantized decode indexer companion.
constexpr bool qsa_dec_q8_supported(const QsaShapes& s, int64_t pages) {
    return pages >= kQsaDecQ8MinPages && s.idx_dim == 128 && s.idx_n_head == 4 && s.idx_block == 4 && s.page_size == 4;
}

/// Quantize FP32 pooled blocks [b0, b1) into compact 160-byte INT8-g16 rows and publish `new_synced` to `*synced_dev`
/// (if non-null). `pooled_stride` is in floats; `q8_stride` is in bytes (160 contiguous, or 160 * layers in 64-block
/// per-layer chunks when interleaved).
void qsa_idx_q8_quantize_range(const float* pooled, int64_t pooled_stride, uint8_t* q8, int64_t q8_stride,
                               int64_t b0, int64_t b1, int32_t* synced_dev, int32_t new_synced, void* stream);

/// Publish a clamped synced block watermark to `*synced_dev` on `stream` (used on rewind/unmap/share-prefix).
void qsa_idx_q8_set_synced(int32_t* synced_dev, int32_t val, void* stream);

/// Solo decode exact two-pass block selection: replaces qsa_block_scores + qsa_block_topk with bit-identical `ids`.
/// `q8_scratch` must hold at least `nq * qsa_dec_q8_query_bytes()` bytes; `scores` (`nq * max_blocks` floats) is
/// used only on short contexts or fallback. Capturable.
void qsa_select_dec_q8_solo(const float* pooled, int64_t pooled_stride, const uint8_t* q8, int64_t q8_stride,
                            const int32_t* synced_dev, const float* dead, const float* q_idx, const int32_t* steps,
                            int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s,
                            float* scores, void* q8_scratch, int32_t* ids, void* stream);

/// Multi-slot segmented batch decode exact two-pass block selection: replaces qsa_block_scores_seg + qsa_block_topk
/// with bit-identical `ids`. Slots with null `idx_q8` or below activation threshold smoothly take the exact FP32
/// path inside the same batch window. Capturable.
void qsa_select_dec_q8_seg(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, int64_t cap, const QsaShapes& s,
                           float* scores, void* q8_scratch, int32_t* ids, void* stream);

}  // namespace basalt::kernels
