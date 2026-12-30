// src/models/xing41/kernels/mla_dsa.hpp - Xing4.1-Flash MLA + DSA + IndexShare CUDA kernel declarations.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::models::xing41 {

// Compressed MLA KV cache row in FP8 mode: 512 E4M3 codes + 4 fp32 scales (128-ch groups) + 64 BF16 rope = 656 B.
inline constexpr int kDsaFp8RowBytes = 512 + (512 / 128) * 4 + 64 * 2;
// Compressed Indexer K cache row in FP8/MXFP4 mode: 64 packed E2M1 bytes + 4 UE8M0 scales (32-ch groups) = 68 B.
inline constexpr int kIdxFp4RowBytes = 64 + 4;

struct RopeTable {
    float step[32]{};
};

/// Builds the YaRN inverse-frequency table shared by interleaved MLA RoPE and NeoX partial indexer RoPE.
inline RopeTable make_yarn_rope_table(int rope_dim, float theta, float factor, int orig_ctx, float beta_fast,
                                      float beta_slow) {
    RopeTable rt{};
    const int half = std::min(rope_dim / 2, 32);
    const double d = (double) rope_dim;
    const double log_base = std::log((double) theta);
    auto find_corr = [&](double n_rot) {
        return (d * std::log((double) orig_ctx / (n_rot * 2.0 * 3.14159265358979323846))) / (2.0 * log_base);
    };
    const double low = std::max(std::floor(find_corr((double) beta_fast)), 0.0);
    double high = std::min(std::ceil(find_corr((double) beta_slow)), d - 1.0);
    if (low == high) high += 0.001;

    for (int i = 0; i < half; ++i) {
        const double pos_freq = std::pow((double) theta, (2.0 * i) / d);
        const double inv_extrap = 1.0 / pos_freq;
        const double inv_interp = 1.0 / ((double) factor * pos_freq);
        double ramp = ((double) i - low) / (high - low);
        if (ramp < 0.0) ramp = 0.0;
        if (ramp > 1.0) ramp = 1.0;
        const double inv = (factor > 1.0f) ? (inv_interp * ramp + inv_extrap * (1.0 - ramp)) : inv_extrap;
        rt.step[i] = (float) inv;
    }
    return rt;
}

/// YaRN attention softmax scale: (qk_head_dim^-0.5) * mscale^2 when factor > 1 and mscale_all_dim != 0.
inline float yarn_attn_scale(int qk_head_dim, float factor, float mscale_all_dim) {
    double s = 1.0 / std::sqrt((double) qk_head_dim);
    if (factor > 1.0f && mscale_all_dim != 0.0f) {
        const double m = 0.1 * (double) mscale_all_dim * std::log((double) factor) + 1.0;
        s *= m * m;
    }
    return (float) s;
}

// ---- Utility / Elementwise kernels (ops.cu) ----

/// Full LayerNorm (mean + variance + weight + bias) over [n_rows, dim].
void layernorm_f32(const float* x, const float* w, const float* b, int n_rows, int dim, float eps, float* out,
                   void* stream);

/// Orthonormal 128-dim Walsh-Hadamard transform in place over [n_rows, 128].
void hadamard_128_f32(float* x, int n_rows, void* stream);

/// SwiGLU: out[i] = silu(gate[i]) * up[i] over n elements.
void swiglu_f32(const float* gate, const float* up, int64_t n, float* out, void* stream);

/// Weighted routed expert sum: out[t, d] += sum_{k=0}^{top_k-1} weights[t, k] * rows[(t*top_k + k), d].
void expert_weighted_sum_add(const float* rows, const float* weights, int n_tokens, int top_k, int n_embd,
                             float* out, void* stream);

/// Expert block bounds for mixed GPU / mapped-host / peer routed expert rows.
inline constexpr int kMaxExpertsPerToken = 8;
inline constexpr int kExpertRows = 8;
inline constexpr int kMaxSumRows = kExpertRows * kMaxExpertsPerToken;

struct RowPtrs {
    const float* p[kMaxSumRows];
};

struct ExpertPlan {
    unsigned long long ptr[kMaxSumRows];
    int32_t start[kMaxSumRows + 1];
    int32_t ng[1];
    int32_t dst[kMaxSumRows];
    int32_t tok[kMaxSumRows];
};

inline constexpr int kPlanWords = (int) (sizeof(ExpertPlan) / 4);

/// out[t][i] = sum_{k=0..K-1} w[t * K + k] * rows.p[t * K + k][i] (overwrites out).
void weighted_sum_block(const RowPtrs& rows, const float* w, int n_tokens, int K, int n, float* out, void* stream);

/// out[t][i] = sum_{k=0..K-1, map[t*K+k] >= 0} w[t * K + k] * rows[map[t * K + k] * n + i] (overwrites out).
void weighted_sum_map(const float* rows, const int32_t* map, const float* w, int n_tokens, int K, int n, float* out,
                      void* stream);

/// Copies n_words (<= kPlanWords) from host src to device dst in stream order via kernel parameters.
void put_words(const void* src, void* dst, int n_words, void* stream);

/// Copies arbitrary n_words from host src to device dst in stream order via chunked put_words launches.
inline void put_words_chunked(const void* src, void* dst, int n_words, void* stream) {
    const auto* s = static_cast<const uint32_t*>(src);
    auto* d = static_cast<uint32_t*>(dst);
    for (int off = 0; off < n_words; off += kPlanWords) {
        const int chunk = (n_words - off) < kPlanWords ? (n_words - off) : kPlanWords;
        put_words(s + off, d + off, chunk, stream);
    }
}

/// Gathers FP16 rows: dst[r, 0..dim) = src[tok[r], 0..dim) for r in 0..rows-1.
void gather_f16(const uint16_t* src, const int32_t* tok, uint16_t* dst, int rows, int dim, void* stream);

/// Interleaved SwiGLU to FP16: out[r, j] = fp16(silu(gu[r, 2*j]) * gu[r, 2*j + 1]) for EXL3/STQ prompt prefill.
void swiglu_interleaved_f16(const float* gu_interleaved, uint16_t* out, int rows, int ff, void* stream);

/// Unpacks kv_b_proj (F32=0, BF16=30, or Q8_0=8) of shape [n_heads * (qk_nope + v_dim), kv_lora] into
/// contiguous FP32 W_UK [n_heads, qk_nope, kv_lora] and W_UV [n_heads, v_dim, kv_lora].
void mla_unpack_kv_b_f32(const void* kv_b, int ggml_type, int n_heads, int qk_nope, int v_dim, int kv_lora,
                         float* w_uk, float* w_uv, void* stream);

/// Unpacks kv_b_proj (F32=0, BF16=30, or Q8_0=8) into FP16 W_UK [n_heads, qk_nope, kv_lora] and W_UV [n_heads, v_dim, kv_lora]
/// for prefill Tensor Core batched GEMMs (half the VRAM traffic of FP32 unpack).
void mla_unpack_kv_b_f16(const void* kv_b, int ggml_type, int n_heads, int qk_nope, int v_dim, int kv_lora,
                         uint16_t* w_uk_f16, uint16_t* w_uv_f16, void* stream);

/// Packs q_nope from q [T, n_heads, qk_nope + qk_rope] into [n_heads, T, qk_nope] FP16 for Tensor Core GEMM.
void mla_pack_q_nope_f16(const float* q, int n_tokens, int n_heads, int qk_nope, int qk_rope, uint16_t* q_nope_ht_f16,
                         void* stream);

/// Converts FP32 array of length n to FP16 (IEEE round-to-nearest-even).
void f32_to_f16(const float* src, uint16_t* dst, int64_t n, void* stream);

/// Direct zero-copy decode Q-absorption (T <= 8, kv_lora % 128 == 0, ggml_type in {F32=0, Q8_0=8, BF16=30}):
/// q_lat[h, t, c] = sum_d q[t, h, d] * kv_b[h * (qk_nope + v_dim) + d, c].
void mla_q_absorb_direct(const void* kv_b, int ggml_type, const float* q, int n_tokens, int n_heads, int qk_nope,
                         int qk_rope, int v_dim, int kv_lora, float* q_lat, void* stream);

/// Direct zero-copy decode V-unabsorption (T <= 8, kv_lora % 32 == 0, ggml_type in {F32=0, Q8_0=8, BF16=30}):
/// o_th[t, h, v] = sum_c o_lat[h, t, c] * kv_b[h * (qk_nope + v_dim) + qk_nope + v, c].
void mla_v_unabsorb_direct(const void* kv_b, int ggml_type, const float* o_lat, int n_tokens, int n_heads, int qk_nope,
                           int v_dim, int kv_lora, float* o_th, void* stream);

/// Packs q_nope from q [T, n_heads, qk_nope + qk_rope] into [n_heads, T, qk_nope] FP32 for strided batched GEMM.
void mla_pack_q_nope_f32(const float* q, int n_tokens, int n_heads, int qk_nope, int qk_rope, float* q_nope_ht,
                         void* stream);

/// Transposes attention output from [n_heads, T, v_dim] into [T, n_heads * v_dim] FP32 for o_proj.
void mla_transpose_o_f32(const float* o_ht, int n_tokens, int n_heads, int v_dim, float* o_th, void* stream);

// ---- MLA + DSA + IndexShare kernels (mla_dsa.cu) ----

/// Interleaved YaRN RoPE on q_rot [T, n_heads, qk_nope + qk_rope], RMSNorm(lora_rms_eps) + interleaved YaRN RoPE
/// on kv_a [T, kv_lora + qk_rope], and store into kv_cache (FP16 or FP8 fp8_ds_mla).
/// `d_rope_step` is a device array of qk_rope/2 floats uploaded from RopeTable::step.
void dsa_qkv_rope_and_store(float* q, const float* kv_a, const float* kv_norm_w, const int32_t* pos, int n_tokens,
                            int n_heads, int qk_nope, int qk_rope, int kv_lora, float lora_rms_eps,
                            const float* d_rope_step, uint8_t* kv_cache, bool fp8, void* stream);

/// Lightning Indexer prepare: LayerNorm(eps) on ik, partial NeoX YaRN RoPE on leading rope_dim of iq and ik,
/// optional Hadamard-128 when fp8 is true, and store ik into idx_k_cache (FP16 or MXFP4).
void dsa_indexer_prepare(float* iq, float* ik, const float* k_norm_w, const float* k_norm_b, const int32_t* pos,
                         int n_tokens, int idx_heads, int idx_dim, int rope_dim, float ln_eps,
                         const float* d_rope_step, uint8_t* idx_k_cache, bool fp8, void* stream);

/// Causal DSA indexer scoring + Top-K selection (win_size == 0):
/// writes top min(top_k, pos[t]+1) indices (lower index wins ties, -1 padded) into out_idx [T, top_k].
/// `scores_buf` must hold at least n_tokens * scores_stride floats where scores_stride >= max(pos[t]) + 1.
void dsa_indexer_topk(const float* iq, const float* iweights, const uint8_t* idx_k_cache, const int32_t* pos,
                      int n_tokens, int idx_heads, int idx_dim, int top_k, bool fp8, float* scores_buf,
                      int scores_stride, int32_t* out_idx, void* stream);

/// Dequantizes `n_keys` rows of `idx_k_cache[k0 .. k0 + n_keys)` into BF16 `[n_keys, idx_dim]` for Tensor-Core GEMM.
void dsa_dequant_idx_k_bf16(const uint8_t* idx_k_cache, int k0, int n_keys, int idx_dim, bool fp8, uint16_t* k_bf16,
                            void* stream);

/// Reduces BF16 cuBLAS dot products `dots[(t * idx_heads + h) * tile_k + j]` across heads (ReLU + weighted sum)
/// into `scores_buf[t * scores_stride + k0 + j]` for causal keys `k0 + j <= pos[t]`.
void dsa_indexer_reduce_tile(const float* dots, const float* iweights, const int32_t* pos, int n_tokens, int idx_heads,
                             int idx_dim, int top_k, int k0, int tile_k, float* scores_buf, int scores_stride,
                             void* stream);

/// Selects causal top-K indices from precomputed `scores_buf` (lower index wins ties, -1 padded when seq_len < top_k).
void dsa_indexer_select_cached(const float* scores_buf, int scores_stride, const int32_t* pos, int n_tokens, int top_k,
                               int32_t* out_idx, void* stream);

/// Maximum Split-K partitions for pre-absorbed MLA FlashDecoding.
inline constexpr int kMlaMaxSplits = 8;

/// Workspace floats required by Split-K MLA for `max_splits` splits, `n_heads` heads, and `max_tokens` tokens.
inline size_t dsa_mla_split_ws_floats(int max_splits, int n_heads, int max_tokens) {
    return (size_t) max_splits * (size_t) n_heads * (size_t) max_tokens * (512u + 2u);
}

/// Pre-absorbed sparse MLA attention (kv_lora == 512, qk_rope == 64, NO attention sink):
/// reads q_lat [n_heads, T, 512], q_full [T, n_heads, qk_nope + 64], kv_cache (FP16 or FP8), sel_idx [T, top_k],
/// applies explicit `attn_scale`, and writes o_lat [n_heads, T, 512] FP32.
/// When `split_ws != nullptr && max_splits > 1`, automatically uses Split-K FlashDecoding for low-T high-top_k decode.
void dsa_mla_attention_preabsorbed(const float* q_lat, const float* q_full, const uint8_t* kv_cache,
                                   const int32_t* sel_idx, int n_tokens, int n_heads, int qk_nope, int top_k,
                                   float attn_scale, bool fp8, float* o_lat, void* stream,
                                   float* split_ws = nullptr, int max_splits = 0, int lat_stride = 0);

/// Tensor-Core FP16 MMA pre-absorbed sparse MLA attention (sm_80+, writes FP16 `o_lat_f16` [n_heads, T, 512]).
/// Returns true if the MMA kernel launched; returns false on pre-sm_80 GPUs so caller can fall back to FP32 + f32_to_f16.
bool dsa_mla_attention_preabsorbed_f16(const float* q_lat, const float* q_full, const uint8_t* kv_cache,
                                       const int32_t* sel_idx, int n_tokens, int n_heads, int qk_nope, int top_k,
                                       float attn_scale, bool fp8, uint16_t* o_lat_f16, void* stream);

// ---- Fused multi-matrix Q8_0 decode GEMV (q8x.cu) ----

inline constexpr int kQ8xMats = 4;

struct Q8xMat {
    const void* w = nullptr;   ///< Q8_0 weight [n_out, n_in]
    const void* x = nullptr;   ///< Q8_1 activation [ncols, n_in]
    float* y = nullptr;        ///< FP32 output [ncols, n_out]
    int n_out = 0;
};

/// Whether `n_in` has a fused Q8x kernel specialization (1024, 2048, 4096, 8192).
bool q8x_mmvq_supported(int n_in);

/// Runs 1..kQ8xMats Q8_0 GEMVs sharing input width `n_in` and `ncols` (1..8) in a single fused launch.
void q8x_mmvq(const Q8xMat* mats, int n, int n_in, int ncols, void* stream);

/// Computes argmax (lowest index on tie) and top-1 softmax probability over `logits[0..n_vocab)` on GPU.
void argmax_softmax_top1(const float* logits, int n_vocab, int32_t* out_id, float* out_conf, void* stream);

/// Coalesced 16-byte gather of selected MLA KV rows from host NUMA VMM into a contiguous VRAM staging buffer
/// (`dst_kv[slot * row_bytes]` with identity `dst_sel[slot] = cell >= 0 ? slot : -1`). CUDA-graph safe.
void dsa_gather_kv_rows(const uint8_t* src_kv, const int32_t* sel_idx, int n_tokens, int top_k, int row_bytes,
                        uint8_t* dst_kv, int32_t* dst_sel, void* stream);

/// Coalesced 4-byte copy of `src_idx[0 .. min(max(pos)+1, max_rows))` from host NUMA VMM into VRAM. CUDA-graph safe.
void dsa_stage_idx_k(const uint8_t* src_idx, const int32_t* pos, int n_tokens, int row_bytes, int max_rows,
                     uint8_t* dst_idx, void* stream);

}  // namespace basalt::models::xing41
