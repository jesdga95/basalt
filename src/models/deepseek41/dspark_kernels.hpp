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
/// With `live_rows` (device, may be null) the pairs of tokens from *live_rows on are skipped: their h_q8_1 is left as is.
void dspark_moe_gate_up(const void* gate_w, const void* up_w, int n_in, int n_ff, const void* x_q8_1, const int32_t* ids,
                        int n_tokens, int k, float clamp, const int32_t* live_rows, void* h_q8_1, void* stream);

/// d[p][r] = down_e[r] . h[p] with down_e [n_out][n_ff] MXFP4 (expert e at e * n_out * row bytes) and h q8_1
/// [pairs][n_ff]. With `live_rows` (device, may be null) the pairs of tokens from *live_rows on get zeros.
void dspark_moe_down(const void* down_w, int n_ff, int n_out, const void* h_q8_1, const int32_t* ids, int n_tokens, int k,
                     const int32_t* live_rows, float* d, void* stream);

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

/// col[v] = logits[v] + w2[v] . w1p for v < n_vocab (w2 bf16 [n_vocab][256], w1p fp32 [256]).
void dspark_markov_bias(const uint16_t* w2, const float* w1p, const float* logits, int n_vocab, float* col,
                        void* stream);

/// *out = sigmoid(w[0..n_hidden) . h + w[n_hidden..n_hidden+256) . w1p).
void dspark_conf(const float* w, const float* h, const float* w1p, int n_hidden, float* out, void* stream);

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

}  // namespace basalt::models::deepseek41
