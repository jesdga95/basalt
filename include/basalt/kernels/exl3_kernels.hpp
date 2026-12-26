// include/basalt/kernels/exl3_kernels.hpp - EXL3 routed experts on the GPU.  The format and the blob layout are in
// include/basalt/kernels/cpu/exl3_cpu.hpp.
//
// The decode kernels compute  y = (H (inner^T (H (suh * x)))) * svh  per matrix on the tensor cores: the weights are
// the mul1 codebook's fp16 values (the fma ExLlamaV3 computes, exact), and each transformed activation is scaled by a
// power of two per 128-value block and split into two fp16 values, hi + lo, so it keeps about 22 bits.  The products
// are summed in fp32, each block's hi and lo sums apart, then scaled back.  An entry's result does not depend on the
// other entries of the call.
//
// The prompt path's dequantizer writes the matrices in the original basis, W = diag(suh) H inner H diag(svh),
// rounded once to fp16, so nothing downstream of it transforms an activation.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Types 160 + 2 K (cpu::exl3_supported) at widths that are whole 128-value blocks.
bool exl3_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;
/// The layout of an EXL3 expert blob.
NativeExpertLayout exl3_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);
/// Bytes of scratch `exl3_expert_grouped` needs for `cap_entries` entries.
size_t exl3_expert_scratch_bytes(int64_t cap_entries, int64_t n_embd, int64_t n_ff);
/// y = x for `n` floats: a token's activation kept for the grouped call.
void exl3_copy_rows(const float* x, float* y, int64_t n, void* stream);

/// native_expert_grouped's contract with `x` the tokens' float rows (n_embd each): group g's blob at grp_ptr[g],
/// its entries [grp_start[g], grp_start[g+1]) read row ent_tok[e] of x and write row ent_dst[e] of `out`.
/// When `gate_softcap > 0`, applies SiTU-GLU: gate_softcap*tanh(g/gate_softcap)*sigmoid(g)*(up_softcap>0 ? up_softcap*tanh(u/up_softcap) : u).
/// Otherwise when `swiglu_limit > 0`, gate is capped at `swiglu_limit` and up is clamped to [-swiglu_limit, swiglu_limit].
void exl3_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                         int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                         int64_t grid_groups, float swiglu_limit = 0.f,
                         float gate_softcap = 0.f, float up_softcap = 0.f);

/// One rate bucket of a multi-rate v8 grouped call (`exl3_expert_grouped_v8`): `count` groups whose
/// indices into `grp_ptr`/`grp_start` live at `grp_idx[off .. off + count)`.
struct Exl3RateBucket {
    int type = 0;        ///< EXL3 or PAIR1 matrix type id
    int off = 0;         ///< start offset in device `grp_idx` array
    int count = 0;       ///< number of groups in this bucket
    size_t up_off = 0;   ///< gate->up byte stride (gate/up buckets only; 0 for down)
};

/// Multi-rate v8 grouped dispatch: runs `exl3_in`, `exl3_mid`, and `exl3_out` ONCE across all groups
/// (using per-group `grp_vec_off`), and launches one `exl3_rows` kernel per unique `gu_type` / `d_type` bucket.
void exl3_expert_grouped_v8(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr,
                            const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                            const int32_t* ent_tok, const uint32_t* grp_vec_off, const uint32_t* grp_down_off,
                            const int32_t* gu_grp_idx, const Exl3RateBucket* gu_buckets, int n_gu_buckets,
                            const int32_t* d_grp_idx, const Exl3RateBucket* d_buckets, int n_d_buckets,
                            int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                            float swiglu_limit = 0.f,
                            float gate_softcap = 0.f, float up_softcap = 0.f);

/// Per-expert device descriptor for CUDA-graph-compatible v8 PAIR1 grouped dispatch (`exl3_expert_grouped_v8_dev`).
struct Exl3ExpertDesc {
    uint32_t vec_off = 0;    ///< byte offset of [suh/svh] vectors inside expert blob
    uint32_t up_off = 0;     ///< byte offset of up matrix inside expert blob
    uint32_t down_off = 0;   ///< byte offset of down matrix inside expert blob
    uint16_t gu_n = 0;       ///< PAIR1 rate N in 16..64 (even) for gate & up
    uint16_t d_n = 0;        ///< PAIR1 rate N in 16..64 (even) for down
    uint16_t gu_window = 16; ///< codeword window width for gate & up: 16 (W16) or 18 (W18)
    uint16_t d_window = 16;  ///< codeword window width for down: 16 (W16) or 18 (W18)
    uint32_t gu_mult = 0, gu_mask0 = 0, gu_mask1 = 0;
    uint32_t d_mult = 0, d_mask0 = 0, d_mask1 = 0;
};

/// Build one `Exl3ExpertDesc` for a PAIR1 (gu_type, d_type) expert at geometry `(n_embd, n_ff)`.
Exl3ExpertDesc exl3_expert_desc_pair1(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);

/// Whether exl3_expert_grouped_v8_dev is built for the geometry: both widths a multiple of four or of five 128-value blocks.
bool exl3_expert_v8_dev_supported(int64_t n_embd, int64_t n_ff) noexcept;

/// Device-planned, CUDA-graph-capturable multi-rate v8 PAIR1 grouped dispatch: reads each active group's
/// descriptor via `expert_descs[ent_expert_ids[ent_dst[grp_start[g]]]]` with no host sync and block-uniform rate dispatch.
void exl3_expert_grouped_v8_dev(int64_t n_embd, int64_t n_ff, const Exl3ExpertDesc* expert_descs,
                                const int32_t* ent_expert_ids, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* x,
                                void* scratch, float* out, void* stream, int64_t grid_groups = 0,
                                float swiglu_limit = 0.f);

/// SwiGLU hidden activations h[e] (in the original basis, before suh_d / Hadamard) computed from the `gu` buffer left
/// in `scratch` by the preceding `exl3_expert_grouped` call; overwritten in place and returned as [cap_entries][n_ff].
const float* exl3_expert_hidden(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, int64_t cap_entries,
                                void* scratch, void* stream, float swiglu_limit = 0.f,
                                float gate_softcap = 0.f, float up_softcap = 0.f);

/// Same for `exl3_expert_grouped_v8` (per-group `grp_vec_off`).
const float* exl3_expert_hidden_v8(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr,
                                   const int32_t* grp_start, const int32_t* n_groups, const uint32_t* grp_vec_off,
                                   int64_t cap_entries, void* scratch, void* stream, float swiglu_limit = 0.f,
                                   float gate_softcap = 0.f, float up_softcap = 0.f);

/// Same for `exl3_expert_grouped_v8_dev` (device-planned per-expert descriptors; matches its `ha`-before-`gu` scratch layout).
const float* exl3_expert_hidden_v8_dev(int64_t n_embd, int64_t n_ff, const Exl3ExpertDesc* expert_descs,
                                       const int32_t* ent_expert_ids, const unsigned long long* grp_ptr,
                                       const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                       int64_t cap_entries, void* scratch, void* stream, float swiglu_limit = 0.f);

/// One expert blob's gate and up in the original basis as fp16, interleaved as the prompt path reads them: row 2r =
/// gate row r, row 2r+1 = up row r, n_embd values each.
void exl3_dequant_gu_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream);
/// The blob's down matrix in the original basis as fp16: n_embd rows of n_ff.
void exl3_dequant_down_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream);
/// The same for up to kDqBatch experts in one launch, each expert's result in its own dst: a single expert's 200
/// gate/up tiles leave the machine mostly idle, four experts' 800 fill it.
void exl3_dequant_gu_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                               void* stream);
void exl3_dequant_down_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                                 void* stream);
/// One expert blob's gate/up and down matrices as fp16 in a single launch when gu_type == d_type.
void exl3_dequant_expert_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst_gu, uint16_t* dst_dn,
                             void* stream);

// ---- EXL3 routed-expert prompt path: raw mul1 trellis -> block_mxfp8 + activation/output Hadamard transforms ------
// The chunk's experts are decoded ONCE to block_mxfp8 weight blocks (128 values = 4 UE8M0 scales + 128 E4M3 codes =
// 132 bytes; [gate | up | down], each matrix rows x cols, (cols/128)*132 bytes a row) for prefill::mxfp8::run; the
// Hadamard transforms stay off the weights (input H(suh * x) on activations, output H(z) * svh on the products).
inline constexpr int kStqMxBatch = 16;    ///< experts one MXFP8 weight batch holds (the scratch strides by it)
inline constexpr int kStqMxRows = 4096;   ///< most pair rows of one batch (activation planes, z row buffer)
inline constexpr int kStqMxSlots = 8;     ///< staging slots of the batch's small device tables (pinned host -> device, per-slot event)
/// Bytes of one expert's block_mxfp8 weights ([gate (n_ff x n_embd) | up | down]), 0 when the widths are not whole
/// 128-value blocks.
size_t exl3_mxfp8_expert_bytes(int64_t n_embd, int64_t n_ff);
/// Decode each expert's gate/up/down mul1 trellises (blobs_dev: device array [n] of blob pointers; all matrices
/// L x L, n_embd == n_ff) to block_mxfp8: expert e at dst + e * stride, role order gate, up, down; k2 = type - 160.
void exl3_expert_to_mxfp8(const void* const* blobs_dev, int n, int64_t L, int k2, uint8_t* dst, size_t stride,
                          void* stream);
/// a[t] = Hnorm(suh * x[tok]) quantized to MXFP8 activation planes for the gate and up products of the expert pair
/// row t belongs to (tok: device [rows] token ids; bounds: device [n + 1] local row bounds of the batch's experts).
void exl3_act_gu_mxfp8(const float* xlat, const int32_t* tok, const void* const* blobs_dev, const int32_t* bounds,
                       int n, int64_t L, int64_t vec_off, uint8_t* gact, uint8_t* uact, int64_t rows, void* stream);
/// g = Hnorm(z_g) * svh_g, u = Hnorm(z_u) * svh_u from z [rows][2F] (gate then up), h = silu(min(g, limit)) *
/// clamp(u), then d = Hnorm(suh_d * h) quantized to MXFP8 activation planes.
void exl3_swiglu_out_mxfp8(const float* z, const void* const* blobs_dev, const int32_t* bounds, int n, int64_t L,
                           int64_t F, int64_t vec_off, float limit, uint8_t* hact, int64_t rows, void* stream);
/// z [rows][L] (fp32, in place) = Hnorm(z) * svh_d.
void exl3_down_out(float* z, const void* const* blobs_dev, const int32_t* bounds, int n, int64_t L, int64_t vec_off,
                   int64_t rows, void* stream);

// ---- dense EXL3 (mul1) projections of a hybrid pack ---------------------------------------------------------
// A dense matrix W [n_in, n_out] stored as one blob: trellis output-major (tile (kt, nt) at nt * (n_in/16) + kt, 4 k2
// uint32 words a tile = 8 k2 uint16), then suh fp16 [n_in] and svh fp16 [n_out]. Type id = 224 + k2 (k2 = 2 K).
constexpr int kDenseExl3TypeBase = 224;
constexpr int kDenseMul1Rows = 256;   ///< rows one dense_mul1_gemm call handles at most (its scratch is sized for it)
inline bool dense_exl3_type(int t) noexcept {
    return t >= kDenseExl3TypeBase + 2 && t <= kDenseExl3TypeBase + 16 &&
           cpu::exl3_supported(t - kDenseExl3TypeBase + cpu::kExl3TypeBase);
}
inline int dense_exl3_k2(int t) noexcept { return dense_exl3_type(t) ? t - kDenseExl3TypeBase : 0; }
inline size_t dense_exl3_blob_bytes(int64_t n_in, int64_t n_out, int k2) noexcept {
    return (size_t) (n_in * n_out * k2 / 16) + 2 * ((size_t) n_in + (size_t) n_out);
}
/// Output rows of a dense EXL3 blob as the quantizer stores them: whole 128-row Hadamard blocks (a 64-row tail matrix
/// such as attn_kv_a_mqa's 576 rows is stored at 640 rows, its padded columns zero).
inline int64_t dense_exl3_rows_padded(int64_t rows) noexcept { return (rows + 127) / 128 * 128; }
/// Bytes `dense_mul1_gemm` needs for `rows` rows (<= kDenseMul1Rows) of an n_in x n_out (true) matrix.
size_t dense_mul1_scratch_bytes(int rows, int64_t n_in, int64_t n_out);
/// y[R, n_out] = x[R, n_in] W for a dense EXL3 blob (type 224 + k2), in blocks of at most kDenseMul1Rows rows; n_out
/// is the true row count (a multiple of 64); the blob holds round_up(n_out, 128) rows.
void dense_mul1_gemm(const void* blob, const float* x, float* y, int n_in, int n_out, int R, int k2,
                     void* scratch, size_t scratch_bytes, void* stream);

// ---- dense EXL3 prompt path: the matrix dequantized once to Q8 planes for prefill::q8::gemm -----------------------
/// Byte offset of the fp16 scales inside the scratch `dense_mul1_to_q8` writes (codes first, 256-byte aligned).
inline size_t dense_q8_scales_offset(int64_t rows, int64_t n_in) noexcept {
    return ((size_t) (dense_exl3_rows_padded(rows) * n_in) + 255u) & ~size_t(255);
}
/// Bytes of the Q8-plane scratch for an n_in x rows matrix: int8 codes [rows_p][n_in] then fp16 scales
/// [n_in/32][rows_p] (rows_p = round_up(rows, 128)), the layout prefill::q8::gemm reads.
inline size_t dense_q8_scratch_bytes(int64_t rows, int64_t n_in) noexcept {
    if (rows <= 0 || n_in <= 0) return 0;
    const int64_t rp = dense_exl3_rows_padded(rows);
    return dense_q8_scales_offset(rows, n_in) + (((size_t) (n_in / 32) * (size_t) rp * 2 + 255u) & ~size_t(255));
}
/// Dequantize a dense EXL3 blob to Q8 planes in `scratch`: codes int8 [rows_p][n_in] at scratch, scales fp16
/// [n_in/32][rows_p] at dense_q8_scales_offset (rows beyond n_out padded zero). n_in a multiple of 128, n_out of 64.
void dense_mul1_to_q8(const void* blob, void* scratch, size_t scratch_bytes, int n_in, int rows, int k2,
                      void* stream);

}  // namespace basalt::kernels
