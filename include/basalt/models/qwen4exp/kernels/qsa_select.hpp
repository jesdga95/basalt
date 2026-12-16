// include/basalt/models/qwen4exp/kernels/qsa_select.hpp - the QSA indexer's block scores and top-k selection,
// for many queries at once and at long context.
//
// The per-token path scores every pooled block with one FP64 block per row (qsa_index_kernel) and selects with a
// single-block kernel that makes 32 bit-serial passes over every CELL (topk_kernel), once per QSA layer and token - a
// large share of a decode token and of a long prompt's time.  Here:
//
//   qsa_block_scores : one warp per (query, block), FP32; relu per indexer head, summed; block n_bid (the
//                      incomplete tail) scores the `dead` key and gets +1e9 when it has cells - which is exactly
//                      what the per-token path reads there, because pooled[n_bid] holds `dead` at that time (in
//                      a chunk it may already hold a block completed later, so it is not read).
//   qsa_block_topk   : one block per query; a 4-pass radix select over the query's n_bid + 1 blocks, each
//                      weighted by its cell count, then the cells emitted in ascending order with ties to the
//                      lowest index - the same selection as topk_kernel, over a quarter of the elements.  On devices with
//                      thread-block clusters a call of up to 16 queries runs it on a cluster of 8 CTAs per query: the same ids.
//
// Queries carry their own step record (pos, n_kv, n_bid, width) as everywhere else in QSA.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>

namespace basalt::kernels {

/// scores [nq, max_blocks]; q_idx [nq, idx_n_head, idx_dim] (normed and rotated); steps [nq, kStepCount]. Every entry
/// below reads pooled row b at pooled + b * pooled_stride (idx_dim: contiguous; a session's interleaved layers: wider).
void qsa_block_scores(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                      int64_t active_blocks = -1,    ///< > 0 launches only this many blocks (the
                                                     ///< batch's largest n_bid + 1; not for a captured graph)
                      bool skip_identity = false,    ///< nothing written when every query's selection is the identity
                                                     ///< (n_kv <= width: the top-k reads no score)
                      const uint8_t* pooled_fp8 = nullptr);  ///< the pooled keys as plain E4M3 codes (--indexer-fp8);
                                                             ///< non-null switches every reader off the FP32 rows - the
                                                             ///< codes decode first, the arithmetic below is unchanged

/// qsa_block_scores for a 256-wide indexer head (Qwen4-MoE): the same scores, a lane holding eight dimensions; qsa_block_scores
/// and qsa_block_scores_seg call it for that geometry.
void qsa_block_scores_wide(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                           const uint8_t* pooled_fp8 = nullptr);  ///< non-null: the pooled keys as plain E4M3 codes,
                                                                  ///< `pooled_stride` bytes apart (--indexer-fp8)

/// The same scores on tensor cores (3xTF32, FP32-level accuracy but another summation order: not bitwise; the tail
/// block n_bid is the warp kernel's arithmetic). For the prompt path; false (nothing launched) on another geometry.
bool qsa_block_scores_tc(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                         const uint8_t* pooled_fp8 = nullptr);

/// The same scores in BF16 MMA (adapted from NInfer's indexer scorer; the prompt path's): BF16 operands, FP32
/// accumulation, so a near-tie can select differently from the FP32 scorers; the tail block n_bid is the warp kernel's
/// arithmetic. False (nothing launched) on another geometry or a card without tensor cores.
/// Whether qsa_block_scores_bf16 runs on the current device for these shapes (it opts in its shared memory once per device).
bool qsa_block_scores_bf16_ready(const QsaShapes& s);
bool qsa_block_scores_bf16(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                           const uint8_t* pooled_fp8 = nullptr);

/// The prompt path's top-k as a partitioned radix select (adapted from NInfer's indexer select; qsa_topk_part.cu):
/// the same ids as qsa_block_topk (block keys are unique: score order over the block index). Each 4096-block partition
/// keeps its best blocks, a query of several partitions then selects among them, 16 lists of candidates a CTA and as
/// many levels of that as the context needs: one path at every depth. `scratch` holds the candidates
/// (qsa_block_topk_part_scratch_bytes for the whole call; a smaller scratch runs the call a slice of queries at a time,
/// none is needed within one partition). False (nothing launched) for another geometry or a scratch too small for one
/// query.
uint64_t qsa_block_topk_part_scratch_bytes(int64_t nq, int64_t max_blocks);
bool qsa_block_topk_part(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* scratch, uint64_t scratch_bytes, void* stream,
                         int64_t active_blocks);

/// ---- THE SELECTION WATCH (--diag-qsa-watch): a flag-gated diagnostic for the needle-selection
/// question - where a watched block ranks in each QSA layer's selection, and by how much it makes or misses
/// the cut.  With `--diag-qsa-watch N`, every decode selection (and the prompt path's last
/// row) launches a one-CTA kernel beside the top-k that reads the same scores, steps and ids and writes one
/// row per (layer, window row) into mapped pinned host memory; nothing else changes - no numerics, no
/// layout, and no kernel at all when the flag is off (the default).  The host reads the rows in
/// `qsa_watch_flush`, which the window's end calls after its stream sync.
///
/// The watch row of one selection call.  `rank` counts the completed blocks with a higher score than the
/// watched block's (`tied_below`: equal-score blocks at a lower index, which the tie rule ranks ahead) -
/// the block makes the cut when `4 * rank + 4 * (tied_below + 1)` fits the `width`-cell budget, and
/// `watch_sel` says whether it actually did.  `cut_score` is the lowest full-block score among the selected
/// cells' blocks, i.e. the selection's threshold in score terms.
struct QsaWatchOut {
    float watch_score;   ///< the watched block's score of this row, as the scorer wrote it
    float cut_score;     ///< the lowest full-block score among the selected cells' blocks
    int32_t rank;        ///< completed blocks ranked ahead of the watched block
    int32_t tied_below;  ///< equal-score blocks at a lower index (the tie rule ranks them ahead)
    int32_t sel_blocks;  ///< distinct full blocks among the selected cells
    int32_t watch_sel;   ///< 1 when the watched block's cells are among the selection
    int32_t n_bid;       ///< the row's completed blocks
    int32_t n_kv;        ///< the row's cached cells
    int32_t width;       ///< the row's selection width in cells
    int32_t pos;         ///< the row's position
    int32_t layer;       ///< the QSA layer's index in the model
    int32_t row;         ///< the row's index within the call
};

/// Arms the watch from the flags (--diag-qsa-watch N, --diag-qsa-watch-scores) before anything runs.
/// Negative N (the default) keeps it off; `qsa_watch_on` then never allocates.  Call it once at startup,
/// before any graph capture.
void qsa_watch_configure(int64_t block, bool verbose);
/// Whether the watch is on (the flag parsed and the mapped rows allocated once).  Call it once before
/// any graph capture runs - `Verifier::init`, the prefill layer, the first decode layer - the allocation
/// must not happen inside one.
bool qsa_watch_on();
/// The watched block, or -1 when the watch is off.
int64_t qsa_watch_block();
/// The watch row of `nq` selection rows into the mapped rows `[slot0, slot0 + nq)` of `layer`.  Flag-gated:
/// returns immediately when the watch is off.  `scores` is `[nq, max_blocks]` as the scorer wrote it,
/// `ids` `[nq, cap]` as the selection wrote it; both stay untouched.  The decode calls' rows stay in
/// `[0, 31)`: a range reaching the prompt path's slot is refused.
void qsa_block_watch(int64_t layer, int64_t slot0, const float* scores, const int32_t* steps, const int32_t* ids,
                     int64_t nq, int64_t max_blocks, int64_t cap, void* stream);
/// The watch row slot of the prompt path's last row (the watch leaves the window rows `[0, 31)` to the
/// decode calls of up to 31 rows).
inline constexpr int64_t kQsaWatchPrefillSlot = 31;
/// Logs the watch rows the finished window's decode calls wrote: rows `[0, rows)` of every layer that has
/// any (the QSA layers; the others stay zero).  `tag` names the caller in the lines.  One line per layer
/// (the last row of the call), or every row with `--diag-qsa-watch-scores`; the prompt path's last-row
/// rows go out once, at the first decode flush.  No-op when the watch is off.
void qsa_watch_flush(int rows, const char* tag);

/// ids [nq, cap] (cells, ascending); `cap` >= the largest selection width.
void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream,
                    int64_t active_blocks = -1);   ///< > 0: no query of the call has more than this many blocks (n_bid + 1;
                                                   ///< the same contract as qsa_block_scores's). The register kernel is
                                                   ///< chosen by this, not by the capacity max_blocks (a long
                                                   ///< --max-context otherwise sends every short prompt to the slow one).
                                                                                                      ///< Omit it for captured graphs whose context can grow after capture.
/// The same ids on a thread-block cluster of 8 CTAs per query (needs thread-block clusters). qsa_block_topk takes it for calls
/// of up to 16 queries. False (nothing launched) where it cannot run: a device without
/// thread-block clusters, or a capacity of more than 65,535 blocks a CTA (16-bit counts between the CTAs). Capturable.
bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream);
/// The original kernel (256 threads, one shared histogram, keys read from memory on every radix pass), for tests and
/// The same ids.
void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream);

/// Two-pass scores for the prompt path (the bound and the rule: qsa_two_pass.hpp): a scores row that qsa_block_topk
/// turns into the ids of qsa_block_scores_tc's row.  Every block is scored once in single-pass TF32, the blocks whose
/// error bound reaches the query's top-k cut-off are scored again with qsa_block_scores_tc's 3xTF32 arithmetic (bit
/// for bit), and a query whose bound cannot be settled has its 16-query tile scored again in full.  The kept blocks
/// hold their single-pass score, so the row is for qsa_block_topk only.  `scratch` (qsa_two_pass_scratch_bytes(nq_cap,
/// max_blocks), 16-byte aligned) holds the key norms qsa_two_pass_keys wrote for this layer and chunk.  False (nothing
/// launched): a card where qsa_block_scores_tc does not run, another geometry, nq > nq_cap, too little scratch.
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks);
/// Once per layer and chunk, after the indexer appends and before the calls: the norms of the pooled keys [0, n_blocks).
bool qsa_two_pass_keys(const float* pooled, int64_t pooled_stride, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream, const uint8_t* pooled_fp8 = nullptr);
bool qsa_block_scores_two_pass(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks,
                               const uint8_t* pooled_fp8 = nullptr);
/// A check right after a two-pass call and its qsa_block_topk, against the 3xTF32 row and ids of the same queries
/// (ref_scores from qsa_block_scores_tc, ref_ids from qsa_block_topk on them): counts the queries whose ids differ,
/// the scored-again blocks whose score is not the 3xTF32 one bit for bit, and the kept blocks whose single-pass score
/// lies outside the bound (two_pass::Stat).  False (nothing launched): too many blocks for its shared-memory marks.
bool qsa_two_pass_check(const float* scores, const int32_t* ids, const float* ref_scores, const int32_t* ref_ids,
                        const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t cap,
                        void* scratch, void* stream);
/// The counters (two_pass::kStatCount of them, this device), read on `stream` (synchronized); reset: zeroed after.
bool qsa_two_pass_stats(unsigned long long* out, bool reset, void* stream);

}  // namespace basalt::kernels
