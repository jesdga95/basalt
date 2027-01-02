// include/basalt/kernels/stq_dense.hpp - dense STQ-Trellis (PAIR1) CUDA kernels:
// decode (T = 1..64, per-128-block scaled FP16 activations, bit-identical across T and position, CUDA-graph-capturable)
// and prompt (M = 1..kChunk, row-invariant tensor-core GEMMs with zero persistent weight dequant buffer).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// A dense STQ-Trellis matrix in device memory: PAIR1 pair-major trellis [rows/32][K/16][2][rate_n] u16 (k2 == 0),
/// or dense EXL3 mul1 pair-major trellis [rows/32][K/16][2][4 k2] u32 (k2 > 0): output tile pairs, tile b of K-tile kt
/// at byte (((pb * K/16 + kt) * 2 + b) * 16 k2), NOT flat [rows/16][K/16] order; followed by n_parts suh[K] fp16
/// vectors and svh[rows] fp16. Both rows and K are multiples of 128; rate_n is even in 24..64 (PAIR1); k2 is one of the
/// EXL3 half-rates (8 or 12, dense EXL3 mul1).
/// `window` is the codeword width: 16 (any rate) or 18 (W18, rates 44..64); the same PAIR1 codebook serves both.
/// `n_parts` is the number of suh parts: 1, or 4 for the dense EXL3 attn_qgkv stack (q, attn-gate, k, v), each part
/// carrying its own suh and activation slot (`part_end` holds the cumulative row end per part).
struct StqDenseMat {
    const uint8_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int64_t rows = 0, K = 0;
    int rate_n = 0;
    int window = 16;
    int k2 = 0;   ///< 0: PAIR1 (rate_n); > 0: EXL3 mul1 (k2 half-bits per weight)
    int n_parts = 1;                     ///< suh parts: 1, or 4 for attn_qgkv (q, attn-gate, k, v)
    const uint16_t* suh_parts[4] = {};   ///< per-part suh pointers (used when n_parts > 1; n_parts == 1 uses `suh`)
    int part_end[4] = {};                ///< cumulative row end per part (n_parts == 1: {rows})
    int slots() const { return n_parts > 1 ? n_parts : 1; }
    /// Output-row activation slot: the part containing `row` (first part_end > row); 0 when n_parts == 1.
    int slot_of(int row) const {
        if (n_parts <= 1) return 0;
        for (int i = 0; i < n_parts; ++i)
            if (part_end[i] > row) return i;
        return n_parts - 1;
    }
    /// Words per (band pair, K-tile) entry of the trellis: PAIR1 rate_n, dense EXL3 8*k2 (two 4*k2-word tiles).
    int rate_words() const { return k2 ? 8 * k2 : rate_n; }
};

/// Carved device scratch for dense STQ decode calls of up to R rows.
struct StqDecodeScratch {
    uint16_t* act_hi = nullptr;   ///< tile-major [slots:2, or 4 when max_k covers n_parts=4][K/16][R][16] fp16 (mma B-fragment order per 16-input tile)
    float* act_inv = nullptr;     ///< coalesced [slots][K/128][R] fp32 per-128-block inverse scales
    float* inner_u = nullptr;     ///< [2][R][max_out] fp32 pre-Hadamard inner product
    int max_rows = 0;
    int64_t max_k = 0;
    int64_t max_out = 0;
};

/// Carved device scratch for dense STQ prompt calls of up to C rows (kChunk).
struct StqPromptScratch {
    static constexpr int kStripRows = 3328;   ///< most rows of an FFN gate/up strip (multiple of 128)
    uint16_t* hi_in = nullptr;     ///< [slots][C][max(E, qd)] fp16 (also base of MXFP8 aliased pool); slots is the carve's
                                   ///< parameter: default 2, museglimmer passes 4 only for a dense EXL3 n_parts=4 attn_qgkv
    float* inv_in = nullptr;       ///< [slots][C][max(E, qd) / 128] fp32
    uint16_t* hi_down = nullptr;   ///< [C][F] fp16 (SwiGLU transformed down activations)
    float* inv_down = nullptr;     ///< [C][F / 128] fp32
    float* u_gu = nullptr;         ///< [2][C][kStripRows] fp32 (gate+up strip outputs)
    int max_rows = 0;
    int64_t max_e = 0;
    int64_t max_f = 0;
    size_t attn_pool_bytes = 0;    ///< contiguous bytes available at hi_in during single-matrix attention calls
    size_t mlp_pool_bytes = 0;     ///< contiguous bytes available at hi_in during MLP (gate+up+down) calls
    uint8_t* spare = nullptr;      ///< memory dead during single-matrix attention calls, for wider weight strips
    size_t spare_bytes = 0;
    bool async_dequant = false;    ///< overlap weight-strip dequant with MXFP8 GEMM (two-card split prompt path)
};

/// Prompt precision mode for dense STQ-Trellis projections (decode T = 1..64 is always FP16).
enum class StqPromptMode {
    Hybrid = 0,     ///< Attention in FP16 (f16 block accum + f32 outer), MLP in MXFP8 (mxf8f6f4, f32 accum)
    Fp16 = 1,       ///< Exact FP16->FP32 path for both Attention and MLP (reference baseline)
    Mxfp8All = 2,   ///< MXFP8 (mxf8f6f4, f32 accum) for both Attention and MLP
};

/// Active prompt mode (defaults to Mxfp8All).
StqPromptMode stq_prompt_mode();
/// Overrides the active prompt mode (for parity tests).
void stq_set_prompt_mode(StqPromptMode mode);

/// Bytes of StqDecodeScratch for up to `rows` rows and projection limits (`max_k` = max(4*max(E, qd), F),
/// `max_out` = max(F, QG, vocab_rows when the model's head is a dense trellis); 4 activation slots are carved when
/// `max_k` covers 4 n_parts=4 matrices (else 2).
size_t stq_decode_scratch_bytes(int rows, int64_t max_k, int64_t max_out);
/// Carves `s` out of a 256-byte-aligned device buffer `base` of at least stq_decode_scratch_bytes().
void stq_decode_scratch_init(StqDecodeScratch& s, void* base, int rows, int64_t max_k, int64_t max_out);

/// Bytes of StqPromptScratch for up to `rows` rows, `max_e` = max(E, qd), and `max_f` = F; `slots` activation slots
/// (default 2: the single-input layout; 4 for a dense EXL3 attn_qgkv with n_parts 4).
size_t stq_prompt_scratch_bytes(int rows, int64_t max_e, int64_t max_f, int slots = 2);
/// Carves `s` out of a 256-byte-aligned device buffer `base` of at least stq_prompt_scratch_bytes().
void stq_prompt_scratch_init(StqPromptScratch& s, void* base, int rows, int64_t max_e, int64_t max_f, int slots = 2);

/// Configures kernel attributes on the current CUDA device ahead of any CUDA graph capture. Safe to call repeatedly.
void stq_dense_prepare_device();

// ---- Decode kernels (T = 1..64, per-128-block scaled FP16 activations, bit-identical across T and position) ----------

/// y[t * ld_y + r] = (W * x[t])_r for T in 1..64. `x` is [T][m.K] in BF16 (`x_bf16` true) or FP32 (`x_bf16` false).
void stq_dense_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int T,
                    const StqDecodeScratch& sc, void* stream);

/// Fused gate + up + SwiGLU for T in 1..64: h = silu(gate * x) * (up * x). Writes BF16 [T][rows] into `act_h` (when
/// non-null) and/or FP32 [T][rows] into `y_f32` (when non-null).
void stq_dense_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, uint16_t* act_h,
                      float* y_f32, int T, const StqDecodeScratch& sc, void* stream);

/// Fused dense STQ MLP for T in 1..64: y = down * (silu(gate * x) * (up * x)), fusing SwiGLU output Hadamard directly
/// with down's input Hadamard + hi/lo split in FP32 without a BF16 round-trip.
void stq_dense_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                   float* y, int64_t ld_y, int T, const StqDecodeScratch& sc, void* stream);

/// Same as stq_dense_gemm, skipping input Hadamard+scale when sc.act_hi/sc.act_inv were populated by a fused producer.
void stq_dense_gemm_prepped(const StqDenseMat& m, float* y, int64_t ld_y, int T, const StqDecodeScratch& sc,
                            void* stream);

// ---- Prompt kernels (M = 1..kChunk, fused on-the-fly PAIR1 decode + row-invariant FP16 tensor-core GEMM) -------------

/// Row-wise RMS norm in FP32 (same 1024-thread reduction order as ffn_end): out[r][i] = rms(x[r]) * w[i].
void stq_rms_norm_f32(const float* x, const float* w, float eps, int rows, int width, float* out, void* stream);

/// y[t * ld_y + r] = (W * x[t])_r for M in 1..kChunk. Row-invariant across M, chunk splits, and GPU splits.
/// `x` is [M][m.K] in FP32 (`x_bf16` false) or BF16 (`x_bf16` true).
void stq_prompt_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                     const StqPromptScratch& sc, void* stream);

/// Fused gate + up + SwiGLU for M in 1..kChunk, writing FP32 [M][rows] into `y_f32` and/or BF16 [M][rows] into `act_h`.
void stq_prompt_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                       uint16_t* act_h, int M, const StqPromptScratch& sc, void* stream);

/// Fused dense STQ prompt MLP for M in 1..kChunk: strips gate+up in L2-friendly chunks of kStripRows, fuses SwiGLU
/// with down's input Hadamard + scaling, then runs down into y[M][ld_y].
void stq_prompt_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                    float* y, int64_t ld_y, int M, const StqPromptScratch& sc, void* stream);

/// Fused RMS norm + dense STQ prompt MLP for M in 1..kChunk: avoids materializing the [M][E] normed FP32 buffer
/// between add_norm and gate/up input Hadamard/quantization.
void stq_prompt_norm_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const float* x,
                         const float* norm_w, float eps, float* y, int64_t ld_y, int M, const StqPromptScratch& sc,
                         void* stream);

}  // namespace basalt::kernels
