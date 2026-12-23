// src/models/deepseek41/dspark_head_1bit.hpp - 1-bit RMS-scaled tensor-core screening head, Q8_0 Markov screening,
// and exact BF16 candidate rescoring for the DeepSeek-V4.1 DSpark drafter.
#pragma once

#include "models/deepseek41/dspark_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {

constexpr int kDsparkHead1BitNIn = 5120;
constexpr int kDsparkHead1BitMaxCols = kDsparkMaxBatchSlots * 5;
constexpr int kDsparkScreenMaxCandGreedy = 256;
constexpr int kDsparkScreenMaxCandStoch = 512;

/// Device bytes of the packed 1-bit RMS-scaled head proxy for `[n_vocab, n_in]` BF16 weights (`0` if unsupported).
size_t dspark_head_1bit_bytes(int n_in, int64_t n_vocab);

/// True when `dspark_head_1bit_score` supports the shape (`n_in == 5120`, `n_vocab > 0 && n_vocab % 16 == 0`,
/// `1 <= ncols <= kDsparkHead1BitMaxCols`).
bool dspark_head_1bit_supported(int n_in, int n_vocab, int ncols);

/// Packs BF16 `[n_vocab, n_in]` row-major weights into the 1-bit int8 tensor-core proxy with per-row RMS scales.
void dspark_head_1bit_pack(const void* bf16_w, int n_in, int64_t n_vocab, void* proxy, void* stream);

/// Scores all `n_vocab` rows against `ncols` Q8_1 activation columns (`x_q8_1`) using the 1-bit proxy, writing
/// approximate base logits to `y[col * n_vocab + row]`.
void dspark_head_1bit_score(const void* proxy, const void* x_q8_1, float* y, int n_in, int n_vocab, int ncols,
                            void* stream);

/// Workspace bytes for `dspark_markov_screen_q8_0` and `dspark_head_rescore_pick`. Must be zero-initialized once
/// before first use (self-resetting across calls and CUDA graph replays).
size_t dspark_head_screen_workspace_bytes();

/// Device bytes of `n_slots` Q8_1-quantized rank-256 Markov embedding rows (`8` Q8_1 blocks per slot).
size_t dspark_markov_w1_q8_bytes(int n_slots);

/// Gathers `n_slots` BF16 rows of `w1` (device or host-mapped pointer) indexed by `tok_batch[s * tok_stride + step_i]`,
/// writes exact FP32 rows to `w1_f32[s * 256]`, quantizes them to Q8_1 in `w1_q8_1`, and (when `dconf` is non-null)
/// completes `dconf[s * conf_stride + step_i] = sigmoid(sum(conf_hp) + conf_w_tail . w1_f32)`.
void dspark_markov_gather_conf(const uint16_t* w1, const float* conf_w_tail, const float* conf_hp,
                               const int32_t* tok_batch, int tok_stride, int step_i, int n_slots, int conf_stride,
                               float* w1_f32, void* w1_q8_1, float* dconf, void* stream);

/// Adds `Q8_0` Markov bias (`w2_q8_0` dot `w1_q8_1`) to `approx_logits[(s * slot_logit_rows + step_i) * n_vocab]`,
/// writes `col_batch[s * n_vocab]`, and computes per-slot candidate screening thresholds inside `screen_ws`.
void dspark_markov_screen_q8_0(const void* w2_q8_0, const void* w1_q8_1, const float* approx_logits, int n_vocab,
                               int n_slots, int slot_logit_rows, int step_i, bool stochastic, float* col_batch,
                               void* screen_ws, void* stream);

/// Selects deterministic top candidates from `col_batch` using `screen_ws` thresholds (capped at 256 greedy or 512
/// stochastic), rescores them against exact BF16 `bf16_w` and exact `w2_q8_0 . w1_f32`, and writes the greedy argmax
/// (or stochastic Philox draw + normalized `kDsparkQMax` proposal support when `stochastic` is true) to
/// `tok_batch[s * tok_stride + step_i + 1]`.
void dspark_head_rescore_pick(const void* bf16_w, const void* x_q8_1, const void* w2_q8_0, const float* w1_f32,
                              const float* col_batch, int n_in, int n_vocab, int n_slots, int slot_logit_rows,
                              int step_i, bool stochastic, const DsparkDrawMeta* draw_meta, int32_t* tok_batch,
                              int tok_stride, int q_rows_per_slot, int32_t* q_ids_batch, float* q_p_batch,
                              void* screen_ws, void* stream);

/// Full-vocab `Q8_0` Markov + greedy argmax for non-BF16 output matrices (reuses `dspark_markov_workspace_bytes()`).
void dspark_markov_step_greedy_q8_0(const void* w2_q8_0, const void* w1_q8_1, const float* logits, int32_t* tok_batch,
                                    int tok_stride, int step_i, int n_vocab, int n_slots, int slot_logit_rows,
                                    void* markov_ws, void* stream);

/// Full-vocab `Q8_0` Markov bias into `col_batch` for non-BF16 output matrices in stochastic sampling mode.
void dspark_markov_bias_q8_0(const void* w2_q8_0, const void* w1_q8_1, const float* logits, int n_vocab, int n_slots,
                             int slot_logit_rows, int step_i, float* col_batch, void* stream);

}  // namespace basalt::models::deepseek41
