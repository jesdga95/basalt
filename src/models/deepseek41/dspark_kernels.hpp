// src/models/deepseek41/dspark_kernels.hpp - device kernels of the DSpark drafter that no shared kernel covers:
// MXFP4 routed experts, the window-latent rotation without a ring write, the Markov head and the confidence dot.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {

constexpr int kMxfp4BlockElems = 32;
constexpr int kMxfp4BlockBytes = 17;   ///< one E8M0 scale byte, then 16 bytes of packed 4-bit values
constexpr int kMxfp4Pad = 16;          ///< bytes a matrix allocation carries past its end

/// Bytes of one expert matrix row of `n_in` elements (n_in a multiple of 128).
inline size_t mxfp4_row_bytes(int n_in) { return (size_t) (n_in / kMxfp4BlockElems) * kMxfp4BlockBytes; }

/// h_q8_1[p] = q8_1(swiglu(gate_e . x[t], up_e . x[t])) for pair p = t * K + k, e = ids[p]; the weights are MXFP4
/// matrices [n_expert][n_ff][n_in] (expert e at e * n_ff * row bytes, 4-byte aligned, followed by kMxfp4Pad readable
/// bytes); x is q8_1 [T][n_in] (kernels::native_quantize_q8_1), the dots int8 (dp4a) per 32 values as llama.cpp's
/// MXFP4 kernels take them; the clamp is the SwiGLU limit. n_in is a multiple of 128 and at most 6144; n_ff is a
/// multiple of 32. h_q8_1 is [pairs][n_ff] q8_1 (bitwise equal to FP32 outputs followed by native_quantize_q8_1).
/// With `live_rows` (device, may be null) the pairs of tokens from *live_rows on are skipped (or when `live_stride > 0`,
/// token `t` belongs to slot `t / live_stride` and is skipped when `t % live_stride >= live_rows[t / live_stride]`).
void dspark_moe_gate_up(const void* gate_w, const void* up_w, int n_in, int n_ff, const void* x_q8_1, const int32_t* ids,
                        int n_tokens, int k, float clamp, const int32_t* live_rows, void* h_q8_1, void* stream,
                        int live_stride = 0);

/// d[p][r] = down_e[r] . h[p] with down_e [n_out][n_ff] MXFP4 (expert e at e * n_out * row bytes) and h q8_1
/// [pairs][n_ff]. With `live_rows` (device, may be null) inactive tokens get zeros (same `live_stride` convention).
void dspark_moe_down(const void* down_w, int n_ff, int n_out, const void* h_q8_1, const int32_t* ids, int n_tokens, int k,
                     const int32_t* live_rows, float* d, void* stream, int live_stride = 0);

/// Workspace bytes required by `dspark_moe_group` (holds up to 256 grouped expert pairs).
size_t dspark_moe_group_workspace_bytes();

/// lab: LAB_DRAFT_COUNT: ++counts[ids[i]] for every id of [n] that is not negative
void dspark_count(const int32_t* ids, int n, unsigned* counts, void* stream);

/// Groups active routed expert pairs (`n_tokens * k <= 256`) by expert id on-device for `dspark_moe_gate_up_grouped`
/// and `dspark_moe_down_grouped`, recording inactive pairs (per `live_rows` / `live_stride`) for zeroing.
void dspark_moe_group(const int32_t* ids, int n_tokens, int k, const int32_t* live_rows, int live_stride,
                      void* workspace, void* stream);

/// Grouped cp.async MXFP4 gate+up+SwiGLU+q8_1 over `group_ws` from `dspark_moe_group`. Bitwise identical to
/// `dspark_moe_gate_up`. Requires 16-byte aligned weight matrices, `n_in` a multiple of 1024, `n_ff` a multiple of 32.
void dspark_moe_gate_up_grouped(const void* gate_w, const void* up_w, int n_in, int n_ff, const void* x_q8_1,
                                const void* group_ws, int max_pairs, float clamp, void* h_q8_1, void* stream);

/// Grouped cp.async MXFP4 down projection over `group_ws` from `dspark_moe_group`. Bitwise identical to
/// `dspark_moe_down`, including zeroing inactive pairs when `has_live` is true. Requires 16-byte aligned `down_w`,
/// `n_ff == 2304`, `n_out` a multiple of 16.
void dspark_moe_down_grouped(const void* down_w, int n_ff, int n_out, const void* h_q8_1, const void* group_ws,
                             int max_pairs, bool has_live, float* d, void* stream);

/// out[t][i] = sum_k w[t*K + k] * d[(t*K + k)][i] + shared[t][i].
void dspark_moe_combine(const float* d, const float* w, const float* shared, int n_tokens, int k, int n, float* out,
                        void* stream);

/// kv = rope(rms_norm(raw) * norm_w) for rows of 512 with the last 64 dims rotated at pos[t]; written to kv_out
/// [T][512] (fp32, may be null) and, when `ring` is not null, as fp16 to slot pos % ring_slots of ring.
void dspark_kv_rope(const float* raw, const float* norm_w, const int32_t* pos, int n_tokens, float eps,
                    const float* rope_freq, float* kv_out, uint16_t* ring, int ring_slots, void* stream);

/// A block's inputs, x as `rows` rows of four streams of n floats: row 0 is `emb` (n floats) in each stream, row r > 0
/// is mask row r - 1 (four streams); cur [rows][n] gets stream 0 of each row and dmeta[0, n_meta) `meta`. `meta` and
/// `emb` may be mapped host memory.
void dspark_block_inputs(const int32_t* meta, int n_meta, const float* emb, const float* mask, int n, int rows,
                         int32_t* dmeta, float* x, float* cur, void* stream);

/// Maximum slots handled by one batched DSpark pass (chunks larger batches internally).
constexpr int kDsparkMaxBatchSlots = 8;

/// Batched block inputs for `n_slots` blocks of `rows_per_slot` rows each. Copies each slot's `meta_stride` metadata
/// words to `dmeta`, builds flattened `dpos_flat[n_slots * rows_per_slot]` and `dsel_flat[n_slots * rows_per_slot * rows_per_slot]`,
/// writes `dlive_slot[s]` and `dtok_batch[s * (rows_per_slot + 1)]`, and initializes `x` and `cur` for all rows.
void dspark_block_inputs_batch(const int32_t* meta, int meta_stride, int n_slots, const float* emb, const float* mask,
                               int n, int rows_per_slot, int32_t* dmeta, int32_t* dpos_flat, int32_t* dsel_flat,
                               int32_t* dlive_slot, int32_t* dtok_batch, float* x, float* cur, void* stream);

/// Compacts the first `dst_rows_per_slot` of each slot's `src_rows_per_slot` rows (n floats each, n a multiple of 4).
void dspark_compact_rows(const float* src, int n_slots, int src_rows_per_slot, int dst_rows_per_slot, int n,
                         float* dst, void* stream);

/// pos[j] = pos0 + j for j < n (n at most 1024).
void dspark_fill_positions(int32_t* pos, int64_t pos0, int n, void* stream);

/// Rows of a staged latent set into the stages' rings: for p in pos0..pos0 + n - 1, ring_l[p % ring_slots] =
/// staged[l][p % stage_slots] (512 fp16 values each) for each of the three stages.
void dspark_commit_rows(const uint16_t* staged, int stage_slots, uint16_t* ring0, uint16_t* ring1, uint16_t* ring2,
                        int ring_slots, int64_t pos0, int n, void* stream);

/// out[r * out_stride + i] = mean over the four hyper-connection streams of x[r][s][i], for `n_rows` rows.
void dspark_hc_mean(const float* x, int n_rows, int n, float* out, int out_stride, void* stream);

/// out[r] = bf16 row `tok[0]` of w1 [rows][256], as fp32.
void dspark_markov_gather(const uint16_t* w1, const int32_t* tok, float* out, void* stream);

/// Batched gather: out[s][0..256) = bf16 row dtok_batch[s * tok_stride + step_i] of w1, for s < n_slots.
void dspark_markov_gather_batch(const uint16_t* w1, const int32_t* dtok_batch, int tok_stride, int step_i, int n_slots,
                                float* out, void* stream);

/// col[v] = logits[v] + w2[v] . w1p for v < n_vocab (w2 bf16 [n_vocab][256], w1p fp32 [256]).
void dspark_markov_bias(const uint16_t* w2, const float* w1p, const float* logits, int n_vocab, float* col,
                        void* stream);

/// Batched Markov bias sharing one read of `w2` across `n_slots <= kDsparkMaxBatchSlots` slots.
/// col_batch[s * n_vocab + v] = logits[(s * slot_logit_rows + step_i) * n_vocab + v] + w2[v] . w1p_batch[s].
void dspark_markov_bias_batch(const uint16_t* w2, const float* w1p_batch, const float* logits, int n_vocab, int n_slots,
                              int slot_logit_rows, int step_i, float* col_batch, void* stream);

/// *out = sigmoid(w[0..n_hidden) . h + w[n_hidden..n_hidden+256) . w1p).
void dspark_conf(const float* w, const float* h, const float* w1p, int n_hidden, float* out, void* stream);

/// Batched confidence dot: dconf_batch[s * conf_stride + step_i] for s < n_slots.
void dspark_conf_batch(const float* w, const float* hcout, int h_rows_per_slot, int step_i, const float* w1p_batch,
                       int n_hidden, int n_slots, int conf_stride, float* dconf_batch, void* stream);

/// Workspace bytes for `dspark_argmax_batch` over `max_slots` slots.
size_t dspark_argmax_batch_workspace_bytes(int max_slots);

/// Batched greedy argmax over `col_batch[s * n_vocab .. +n_vocab)` for s < n_slots; writes the lowest-index maximum to
/// `dtok_batch[s * tok_stride + dst_offset]`. Bitwise identical tie-breaking to `argmax_index`.
void dspark_argmax_batch(const float* col_batch, int n_vocab, int n_slots, int32_t* dtok_batch, int tok_stride,
                         int dst_offset, void* workspace, void* stream);

/// Workspace bytes for `dspark_markov_stage_w1`, `dspark_markov_step_greedy*`, and `dspark_markov_bias_conf*`.
/// Must be zero-initialized once before first use (self-resetting across calls and CUDA graph replays).
size_t dspark_markov_workspace_bytes();

/// Precomputes per-lane partial sums of `w[0..n_hidden) . hcout[s, i]` into `conf_hp[(s * conf_stride + i) * 256]`
/// for `s < n_slots` and `i < n_steps`, matching `dspark_conf` accumulation order bit-for-bit.
void dspark_conf_h(const float* w, const float* hcout, int h_rows_per_slot, int n_steps, int n_hidden, int n_slots,
                   int conf_stride, float* conf_hp, void* stream);

/// Stages the BF16 Markov row(s) of `dtok[s * tok_stride + step_i]` for `s < n_slots` from `w1` (mapped host or
/// device memory) into the device-resident buffer inside `workspace`, so multi-block Markov kernels read L2 VRAM.
void dspark_markov_stage_w1(const uint16_t* w1, const int32_t* dtok, int tok_stride, int step_i, int n_slots,
                            void* workspace, void* stream);

/// Fused solo confidence tail + Markov bias + greedy argmax reading the staged `w1` row from `workspace`.
/// Writes `*tok_out` and (if non-null) `*conf_out`. When `w1_next` is non-null, the final reduction warp stages
/// `w1_next[*tok_out]` into `workspace` for the following step. Bitwise identical to `dspark_markov_gather` +
/// `dspark_conf` + `dspark_markov_bias` + `argmax_index`.
void dspark_markov_step_greedy(const uint16_t* w1_next, const uint16_t* w2, const float* logits,
                               const float* conf_w_tail, const float* conf_hp_row, int n_vocab, int32_t* tok_out,
                               float* conf_out, void* workspace, void* stream);

/// lab (LAB_W2=8): the second Markov table as bytes with a scale a row, and a chain step over it, reading the staged `w1` row from `workspace` as
/// dspark_markov_step_greedy does (`w1_next`: the picked token's row is staged for the step behind it). conf0[0..step): the chances of the chain's steps
/// so far; below `least` together, the step is not computed (its chance 0). `col`: the whole column for a sampler, else the best token to *tok_out.
void dspark_w2_bytes(const uint16_t* w2, int n_vocab, int8_t* q, float* scale, void* stream);
void dspark_markov_bytes(const uint16_t* w1_next, const int8_t* w2, const float* scale, const float* logits, const float* conf_w_tail, const float* conf_hp_row,
                         int n_vocab, const float* conf0, int step, float least, float* col, int32_t* tok_out, float* conf_out, void* workspace, void* stream);

/// Fused batched confidence tail + Markov bias + greedy argmax for `n_slots` in 1..kDsparkMaxBatchSlots, reading
/// staged `w1` rows from `workspace` and tail-staging each slot's picked row from `w1_next` when non-null.
void dspark_markov_step_greedy_batch(const uint16_t* w1_next, const uint16_t* w2, const float* logits,
                                     const float* conf_w_tail, const float* conf_hp, int32_t* dtok_batch,
                                     int tok_stride, int step_i, int n_vocab, int n_slots, int slot_logit_rows,
                                     int conf_stride, float* dconf_batch, void* workspace, void* stream);

/// Fused solo confidence tail + Markov bias reading the staged `w1` row from `workspace`, writing `col[0..n_vocab)`
/// for stochastic sampling.
void dspark_markov_bias_conf(const uint16_t* w2, const float* logits, const float* conf_w_tail,
                             const float* conf_hp_row, int n_vocab, float* col, float* conf_out,
                             const void* workspace, void* stream);

/// Fused batched confidence tail + Markov bias reading staged `w1` rows from `workspace`, writing
/// `col_batch[n_slots * n_vocab]` for sampling.
void dspark_markov_bias_conf_batch(const uint16_t* w2, const float* logits, const float* conf_w_tail,
                                   const float* conf_hp, int step_i, int n_vocab, int n_slots, int slot_logit_rows,
                                   int conf_stride, float* col_batch, float* dconf_batch, const void* workspace,
                                   void* stream);

constexpr int kDsparkQMax = 64;   ///< maximum proposal support size (matches kernels::kSamplerNarrowMax)

/// Device-staged sampling parameters for one stochastic DSpark draft block, read from device memory so the draw head
/// graph captures once per block length and replays across changing positions, seeds, and sampling settings.
struct DsparkDrawMeta {
    int64_t pos = 0;           ///< anchor position; draft step `step_i` proposes position `pos + 1 + step_i`
    uint64_t seed = 0;         ///< request Philox seed (kPhiloxDraft stream)
    int32_t top_k = 64;        ///< 1..kDsparkQMax
    int32_t min_keep = 1;
    float temperature = 0.0f;  ///< > 0 enables stochastic draw
    float top_p = 1.0f;
    float min_p = 0.0f;
};

/// Scratch bytes `dspark_sample_row` needs for one row (at most 64 blocks of kDsparkQMax int2 candidates).
size_t dspark_sample_workspace_bytes();

/// Stochastic draft draw from one vocab-sized logit row `logits[n_vocab]`, using the exact selection order and
/// top_k -> top_p -> min_p -> temperature chain of `basalt::kernels::sample_tokens`, Philox(seed, pos + 1 + step_i,
/// kPhiloxDraft). Writes the drawn token to `*pick_out` and its normalized proposal support to `q_ids_out[kDsparkQMax]`
/// (-1 padded) and `q_p_out[kDsparkQMax]` (0.0f padded). `meta` is a device pointer; `workspace` holds at least
/// `dspark_sample_workspace_bytes()` bytes. Capturable in a CUDA graph.
void dspark_sample_row(const float* logits, int n_vocab, const DsparkDrawMeta* meta, int step_i, int32_t* pick_out,
                       int32_t* q_ids_out, float* q_p_out, void* workspace, void* stream);

/// Batched draft draw over `col_batch[s * n_vocab ..]` for s < n_slots (supports mixed greedy & stochastic slots).
/// Writes pick to `dtok_batch[s * tok_stride + step_i + 1]` and proposal support to slot `s` step `step_i`.
/// `workspace` holds at least `n_slots * dspark_sample_workspace_bytes()` bytes.
void dspark_sample_batch(const float* col_batch, int n_vocab, const DsparkDrawMeta* meta_batch, int step_i, int n_slots,
                         int32_t* dtok_batch, int tok_stride, int q_rows_per_slot, int32_t* q_ids_batch,
                         float* q_p_batch, void* workspace, void* stream);

}  // namespace basalt::models::deepseek41
