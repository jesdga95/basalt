// CUDA kernels for the Muse-Glimmer TP2 engine (sm_75).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "quant_types.hpp"

namespace gl {

constexpr int kMaxT = 16;

struct Q8S {
    int8_t* q = nullptr;
    uint16_t* d = nullptr;
};
void q8k_to_q8s(const void* src, size_t row_stride, int nrows, int ncols, Q8S& out, cudaStream_t s);
void q8_0_to_q8s(const void* src, size_t row_stride, int nrows, int ncols, Q8S& out, cudaStream_t s);
void bf16_to_q8s(const void* src, size_t row_stride, int nrows, int ncols, Q8S& out, cudaStream_t s);
void q8s_gemv(const Q8S& w, int rows, int cols, const void* y, float* out, int out_stride, int T, cudaStream_t s);
void dequant_q8s_f16(const Q8S& w, int nrows, int ncols, __half* dst, cudaStream_t s);

struct Q6S {
    uint4* ql = nullptr;     // 16B per 32-value group
    uint2* qh = nullptr;     // 8B per 32-value group
    uint16_t* sc = nullptr;  // 2 x int8_t per 32-value group
    uint16_t* d = nullptr;   // 1 x half per 256-value block
};
void q6k_to_q6s(const void* src, size_t row_stride, int nrows, int ncols, Q6S& out, cudaStream_t s);
void q6s_gemv(const Q6S& w, int rows, int cols, const void* y, float* out, int out_stride, int T, cudaStream_t s);
void dequant_q6s_f16(const Q6S& w, int nrows, int ncols, __half* dst, cudaStream_t s);

struct Q4KS {
    uint4* q = nullptr;       // 16B nibbles per 32-value group
    uint16_t* ab = nullptr;   // low byte: 6-bit scale (0..63), high byte: 6-bit min (0..63)
    uint32_t* dm = nullptr;   // one packed half2 (d, dmin) per 256-value block (8 groups)
};

// A Muse-Glimmer .basalt pack's NVFP4 matrix (pack type 45, NVFP4_PLANES) as the engine holds it: the E2M1 codes
// nibble-packed row-major (byte j of a row holds value 2j in its low nibble and 2j+1 in its high), one raw UE4M3
// scale byte per 16 values row-major — decoded in-place and halved in registers because the codes' int8 form is the
// E2M1 value doubled for dp4a — and the matrix's FP32 tensor scale (the pack's <name>.scale). A value is
// kvalues_fp4[code] * (ue4m3(sc) * 0.5f) * S, matching the true weight bit-for-bit.
struct NVF4 {
    const uint8_t* codes = nullptr;  // [nrows][ncols/2]
    const uint8_t* sc = nullptr;     // [nrows][ncols/16], raw UE4M3 bytes
    float S = 0.f;                   // weight_scale_2
};
#ifndef GL_IQ4S_DEFINED
#define GL_IQ4S_DEFINED
struct IQ4S {
    uint4* q = nullptr;      // 16B nibbles per 32-value group (low nibble: 0..15, high nibble: 16..31)
    int8_t* sc = nullptr;    // 1B exact integer sub-scale per 32-value group (IQ3_S/IQ3_XXS/IQ4_XS/IQ2_XXS)
    uint16_t* sc2 = nullptr; // 2B packed (int8_t lo, int8_t hi) sub-scales per 32-value group (Q3_K/IQ2_S/IQ2_XS/Q2_K)
    uint16_t* m2 = nullptr;  // 2B packed (uint8_t m_lo, uint8_t m_hi) min scales per 32-value group (Q2_K)
    uint32_t* bd = nullptr;  // 4B FP32 block scale per 256-value super-block (or packed half2 dm for Q2_K)
    uint32_t orig_type = 0;  // T_IQ3_S, T_IQ3_XXS, T_IQ4_XS, T_Q3_K, T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_Q2_K
};
#endif

struct QWeight {
    const void* data = nullptr;   // device pointer to the local row slice (or column slice base)
    uint32_t type = 0;
    int nrows = 0, ncols = 0;
    size_t row_stride = 0;        // bytes between consecutive source rows
    Q4KS ks;                      // split Q4_K layout (when q != nullptr, data is released)
    Q8S q8s;                      // split Q8_0 layout
    Q6S q6s;                      // compact split Q6_K layout (lossless, 210B / 256 weights)
    IQ4S iq4s;                    // lossless 4-bit SOA layout for IQ3_S/IQ3_XXS/IQ4_XS/Q3_K
    NVF4 nv;                      // pack NVFP4 planes as the engine's clean layout (when codes != nullptr, data is null)
};

// INT8 prefill path: per-row scaled int8 weights/activations and the int32->F16 scale epilogue.
void dequant_q4ks_to_i8_row(const Q4KS& w, int nrows, int ncols, int groups, int8_t* dst, float* scale,
                            int scale_stride, cudaStream_t s);
void dequant_q6s_to_i8_row(const Q6S& w, int nrows, int ncols, int groups, int8_t* dst, float* scale,
                           int scale_stride, cudaStream_t s);
void dequant_q8s_to_i8_row(const Q8S& w, int nrows, int ncols, int groups, int8_t* dst, float* scale,
                           int scale_stride, cudaStream_t s);
void dequant_iq4s_to_i8_row(const IQ4S& w, int nrows, int ncols, int groups, int8_t* dst, float* scale,
                            int scale_stride, cudaStream_t s);
void quantize_f16_to_i8_row(const __half* x, int rows, int cols, int groups, int8_t* dst, float* scale,
                            cudaStream_t s);
// NVFP4 pack planes -> block-256 WHT -> per-row scaled int8 in one pass (no FP16 weight materialisation).
void dequant_nvf4_to_i8_row(const NVF4& w, int nrows, int ncols, int8_t* dst, float* scale, cudaStream_t s);
void i8_scale_sum_f16(const int32_t* c, int M, int n_tile, int n_off, int out_ld, const float* ascale, int groups,
                      const float* wscale, int wscale_stride, __half* out, cudaStream_t s);
void i8_scale_split_qgkv_f32(const int32_t* c, int M, int qd, int kd, const float* ascale, const float* wscale,
                             float* q, float* gate, float* k, float* v, cudaStream_t s);
void i8_scale_swiglu_f16(const int32_t* cg, const int32_t* cu, int M, int N, const float* ascale,
                         const float* wg_scale, const float* wu_scale, __half* out, cudaStream_t s);
// Bit-identical fused SwiGLU + block-256 WHT row quantisation (eliminates the pf_hh_ HBM round trip).
void i8_scale_swiglu_quant_i8(const int32_t* cg, const int32_t* cu, int M, int N, const float* ascale,
                              const float* wg_scale, const float* wu_scale, int8_t* dst, float* row_scale,
                              cudaStream_t s);
// Bit-identical fused attention gate + block-256 WHT row quantisation (eliminates pf_xh_ HBM round trip).
void attn_gate_quant_i8(const float* o, const float* gate, int8_t* dst, float* row_scale, int rows, int nhead, int hd,
                        cudaStream_t s);

// Fused multi-segment NVFP4 GEMV (same block_q8_1 activations and exact per-row arithmetic as nvf4_gemv).
struct Nvf4Segs {
    const uint8_t* codes[4] = {};
    const uint8_t* sc[4] = {};
    float S[4] = {};
    int cum[4] = {};
    float* out[4] = {};
    int out_stride[4] = {};
    int nsegs = 0;
};
void nvf4_gemv_segs(const Nvf4Segs& segs, int cols, const void* y, int T, cudaStream_t s);

void quantize_q8_1(const float* x, void* q, int ncols, int rows, cudaStream_t s);

// out[t][r] = W[r] . x[t], t < T (T <= 16). y: q8_1 rows [T][ncols/32]. out: [T][out_stride].
void mmvq_dense(const QWeight& w, const void* y, int ystride, int T, float* out, int out_stride, cudaStream_t s);
// BF16 matrices (a pack drafter's selector hidden and convolution projections) against q8_1 activation rows.
void mmvq_dense_bf16(const QWeight& w, const void* y, int ystride, int T, float* out, int out_stride, cudaStream_t s);

// NVFP4 (pack type 45): lift one matrix's slice out of the pack's NVFP4_PLANES bytes into the engine's clean NVF4
// layout. rows_total/K describe the whole plane tensor (rows a multiple of 128, K a multiple of 64); [row0, row0+
// rows_loc) x [col0, col0+cols_loc) is the slice held (cols a multiple of 64). S is the tensor's FP32 scale. The
// returned codes/sc are device allocations the caller tracks; host_planes is the mapped pack bytes.
void nvf4_load(const void* host_planes, int rows_total, int K, int row0, int col0, int rows_loc, int cols_loc, float S,
               NVF4& out, cudaStream_t s);
void nvf4_gemv(const NVF4& w, int rows, int cols, const void* y, float* out, int out_stride, int T, cudaStream_t s);
void dequant_nvf4_f16(const NVF4& w, int nrows, int ncols, __half* dst, cudaStream_t s);
// Decode selected rows to float: rowids index the matrix's own rows (embed_text) or global ids offset by lo
// (embed_prefill's card slice).
void nvf4_rows(const NVF4& w, int ncols, const int* rowids, int nids, float* out, cudaStream_t s);
// Embedding lookup over global ids: rows outside [lo, lo+rows_held) come back zero (embed_prefill's card slice).
void nvf4_embed_rows(const NVF4& w, int ncols, int lo, int rows_held, const uint32_t* ids, int nids, float* out,
                     cudaStream_t s);
// Each logits row's columns [cap, stride) become -INFINITY (a padded vocabulary's zero rows must not be sampled).
void logits_mask_tail(float* logits, int rows, int stride, int cap, cudaStream_t s);

// dequantize selected rows (float output), using the table's row stride and type
void dequant_rows(const void* table, uint32_t type, size_t row_stride, int ncols, const int* ids, int nids,
                  float* out, cudaStream_t s);

void rmsnorm_rows(float* x, int rows, int n, const float* weight, float eps, bool centered, cudaStream_t s);
void rmsnorm_heads(float* x, int rows, int nheads, int hd, const float* weight, float post_scale, float eps,
                   cudaStream_t s);
void rope_rows(float* x, int rows, int nheads, int hd, const float* inv_freq, int pos0, cudaStream_t s, bool neox = false,
               const int* pos0p = nullptr);

void add_rows(float* dst, const float* src, int rows, int n, cudaStream_t s);
void swiglu_rows(const float* gate, const float* up, float* out, int rows, int n, cudaStream_t s);
void attn_gate_rows(float* o, const float* gate, int rows, int nhead, int hd, cudaStream_t s);
struct Q4S {
    uint4* q = nullptr;
    uint16_t* d = nullptr;
};
void q4s_convert(const void* src, size_t row_stride, int nrows, int ncols, uint4* q, uint16_t* d, cudaStream_t s);
void q4s_gemv(const Q4S& w, int rows, int cols, const void* y, float* out, int out_stride, int T, cudaStream_t s);
void q4s_gemv_segs(const Q4S* w, const int* rows, float* const* out, const int* out_stride, int n, int cols,
                   const void* y, int T, cudaStream_t s);
void rmsnorm_to_quant_q8_1(const float* x, float* xn, int rows, int n, const float* w, float eps, void* q8,
                           cudaStream_t s);
void drafter_qk_prep_store(float* q, float* k, const float* v, float* kdst, float* vdst, int cap, int rows, int nhead,
                           int nkv, int hd, const float* qnorm, const float* knorm, const float* inv_freq, int pos0,
                           const int* pos0p, bool neox, float qscale, float eps, cudaStream_t s);
void q4k_to_q4ks(const void* src, size_t row_stride, int nrows, int ncols, Q4KS& out, cudaStream_t s);
void q4ks_gemv(const Q4KS& w, int rows, int cols, const void* y, float* out, int out_stride, int T, cudaStream_t s);
void q4ks_gemv_segs(const Q4KS* w, const int* rows, float* const* out, const int* out_stride, int n, int cols,
                    const void* y, int T, cudaStream_t s);
void dequant_q4ks_f16(const Q4KS& w, int nrows, int ncols, __half* dst, cudaStream_t s);
void q4ks_gemm_mma(const Q4KS& w, int nrows, int ncols, const __half* xh, int M, float* out, cudaStream_t s);
void to_iq4s(const void* src, uint32_t type, size_t row_stride, int nrows, int ncols, IQ4S& out, cudaStream_t s);
void iq4s_gemv(const IQ4S& w, int rows, int cols, const void* y, float* out, int out_stride, int T, cudaStream_t s);
void iq4s_gemv_segs(const IQ4S* w, const int* rows, float* const* out, const int* out_stride, int n, int cols,
                    const void* y, int T, cudaStream_t s);
void dequant_iq4s_f16(const IQ4S& w, int nrows, int ncols, __half* dst, cudaStream_t s);

struct alignas(8) KvQ8 {
    int8_t qs[128];
    __half d[4];
};
static_assert(sizeof(KvQ8) == 136, "KvQ8 must be 136 bytes");

constexpr int kAttnSplitK = 32;

void store_kv_q8(KvQ8* dst, const float* src, int rows, int pos0, int cap, cudaStream_t s);
void cast_f32_f16(const float* src, __half* dst, int n, cudaStream_t s);
void dequant_kv_chunk(const KvQ8* kv, int cap, int start, int n, __half* out, cudaStream_t s);
void attn_state_init(float* mx, float* l, float* o, int M, cudaStream_t s);
void attn_softmax_update(const float* scores, __half* probs, float* mx, float* l, float* scale_old,
                         int M, int nkeys, int key_start, int pos0, int nhead, int window, cudaStream_t s);
void attn_accum(float* o, const float* ochunk, const float* scale_old, int M, cudaStream_t s);
void attn_normalize(float* o, const float* l, int M, cudaStream_t s);

void rmsnorm_quant_q8_1(const float* x, int rows, int n, const float* w, float eps, void* q8, cudaStream_t s);
void rmsnorm_to(const float* x, float* xn, int rows, int n, const float* w, float eps, cudaStream_t s);
void norm_add_rows(float* x, const float* o, int rows, int n, const float* w, float eps, cudaStream_t s);
// Reduce fused into the tail: o2 is the peer rank's partial, summed inline (peer access) in place of a separate
// allreduce kernel. Bit-identical to reduce-then-tail.
void norm_add_reduce_rows(float* x, const float* o, const float* o2, int rows, int n, const float* w, float eps,
                          cudaStream_t s, const uint32_t* my_flag = nullptr, const uint32_t* ep_base = nullptr,
                          int ex_idx = 0);
void norm_add_reduce_quant_q8_1(float* x, const float* o, const float* o2, int rows, int n, const float* w_post,
                                float post_eps, const float* w_next, float rms_eps, void* q8, cudaStream_t s,
                                const uint32_t* my_flag = nullptr, const uint32_t* ep_base = nullptr,
                                int ex_idx = 0);
void peer_publish_flag(uint32_t* peer_flag, const uint32_t* ep_base, cudaStream_t s);
void norm_add_rmsnorm_quant_q8_1(float* x, const float* o, int rows, int n, const float* w_post, float post_eps,
                                const float* w_next, float rms_eps, void* q8, cudaStream_t s);
void swiglu_quant_q8_1(const float* g, const float* u, int rows, int n, void* q8, cudaStream_t s);
void swiglu_quant_q8_1_strided(const float* g, const float* u, int rows, int n, int out_stride_blocks,
                                int out_block_off, void* q8, cudaStream_t s);
void qk_norm_rope(float* q, float* k, int rows, int nhead, int nkv, int hd, const float* qnorm,
                  const float* knorm, const float* inv_freq, int pos0, bool rope, float qscale, float eps,
                  cudaStream_t s, const int* pos0p = nullptr);
void store_kv_q8_pair(KvQ8* kdst, KvQ8* vdst, const float* k, const float* v, int rows, int pos0, int cap,
                      cudaStream_t s, const int* pos0p = nullptr);
void qk_norm_rope_store_kv(float* q, float* k, const float* v, KvQ8* kdst, KvQ8* vdst, int cap, int rows, int nhead,
                           int hd, const float* qnorm, const float* knorm, const float* inv_freq, int pos0, bool rope,
                           float qscale, float eps, cudaStream_t s, const int* pos0p = nullptr);
void attn_q8_fast(const float* q, const KvQ8* kv_k, const KvQ8* kv_v, int cap, int rows, int nhead, int pos0,
                  int window, float* out, cudaStream_t s, const int* pos0p = nullptr);
void attn_q8_fast_split(const float* q, const KvQ8* kv_k, const KvQ8* kv_v, int cap, int rows, int nhead, int pos0,
                        int window, int nparts, float* part_o, float* part_ml, cudaStream_t s,
                        const int* pos0p = nullptr);
void attn_q8_tc_split(const float* q, const KvQ8* kv_k, const KvQ8* kv_v, int cap, int rows, int nhead, int pos0,
                      int window, int nparts, float* part_o, float* part_ml, cudaStream_t s,
                      const int* pos0p = nullptr);
void attn_q8_gqa_split(const float* q, const KvQ8* kv_k, const KvQ8* kv_v, int cap, int rows, int nhead, int pos0,
                       int window, int nparts, float* part_o, float* part_ml, cudaStream_t s,
                       const int* pos0p = nullptr, unsigned pair_ok = 0);
void attn_q8_fast_merge(const float* part_o, const float* part_ml, int rows, int nhead, int nparts, float* out,
                        cudaStream_t s);
void attn_q8_fast_merge_gate_q8(const float* part_o, const float* part_ml, const float* gate, int rows, int nhead,
                                int nparts, void* q8, cudaStream_t s);
void attn_gate_quant_q8(const float* attn_o, const float* gate, int rows, int nhead, int hd, void* q8, cudaStream_t s);
void cast_f16_f32(const __half* src, float* dst, int n, cudaStream_t s);
void logits_argmax(const float* logits, int rows, int local_vocab, int vocab_offset, int* out_ids, float* out_vals,
                   cudaStream_t s);
constexpr int kMaxCand = 512;
// Multi-block working set for the sampling head's top-256 selection (one row's state per slot, rows <= 16).
struct SampleScratch {
    float part_max[16 * 24];
    float part_sum[16 * 24];
    int hist[16 * 2048];      // one radix histogram per row, zeroed between passes by the choosing block
    int arrive[16];           // per-row last-block tickets for the histogram passes
    int gcnt[16];             // candidate fill counter, shared by both gather phases
    uint32_t prefix[16];      // refined radix key of the 256th value
    int remaining[16];        // how many more candidates each pass still owes
};
void logits_sample_cand(float* logits, int rows, int local_vocab, int vocab_offset, float out_mult, float softcap,
                        float inv_t, float thresh, int* cand_ids, float* cand_vals, int* cand_cnt, float* out_max,
                        float* out_sum, cudaStream_t s, SampleScratch* scratch = nullptr);
// Stage a full-attention KvQ8 prefix [from, to) into contiguous F16 rows (FA2 prompt attention's input).
void stage_kv_f16(const KvQ8* kv_k, const KvQ8* kv_v, __half* dk, __half* dv, int from, int to, cudaStream_t s);
void stage_kv_ring_f16(const KvQ8* kv_k, const KvQ8* kv_v, int cap, __half* dk, __half* dv, int key_start, int nkeys,
                       cudaStream_t s);
void pf_flash_attn_q8(const float* q, const KvQ8* kv_k, const KvQ8* kv_v, int cap, int rows, int nhead, int pos0,
                      int window, float* out, cudaStream_t s);
void allreduce2_peer(float* b0, float* b1, size_t n, cudaStream_t s);

// prefill helpers
void dequant_matrix_f16(const void* src, uint32_t type, size_t nblocks, __half* dst, cudaStream_t s);
void rmsnorm_to_f16(const float* x, __half* xh, int rows, int n, const float* w, float eps, cudaStream_t s);
void swiglu_to_f16(const float* g, const float* u, __half* out, int rows, int n, cudaStream_t s);
void swiglu_f16_to_f16(const __half* g, const __half* u, __half* out, int rows, int n, cudaStream_t s);
void swiglu_interleaved_f16(const __half* gu, __half* out, int rows, int n, cudaStream_t s);
void split_qgkv_f16_to_f32(const __half* src, int rows, int qd, int kd, float* q, float* gate, float* k, float* v,
                           cudaStream_t s);
void allreduce2_peer_f16(__half* b0, __half* b1, size_t n, cudaStream_t s);
void norm_add_rows_f16(float* x, const __half* o, int rows, int n, const float* w, float eps, cudaStream_t s);
void norm_add_rmsnorm_f16(float* x, const __half* o, __half* xh, int rows, int n, const float* w_post, float post_eps,
                          const float* w_next, float rms_eps, cudaStream_t s);
// Bidirectional P2P reduce+norm variants: each GPU reads its own partial + peer's partial over P2P directly
// without writing back the reduced buffer, halving inter-GPU traffic and eliminating two kernel barriers.
void norm_add_reduce_rows_f16(float* x, const __half* o0, const __half* o1, int rows, int n, const float* w,
                              float eps, cudaStream_t s);
void norm_add_reduce_rmsnorm_f16(float* x, const __half* o0, const __half* o1, __half* xh, int rows, int n,
                                 const float* w_post, float post_eps, const float* w_next, float rms_eps,
                                 cudaStream_t s);
void add_tap_halves_f16_to_f32(float* dst, const __half* h0, const __half* h1, int rows, int half, cudaStream_t s);
void attn_gate_to_f16(const float* o, const float* gate, __half* out, int rows, int nhead, int hd, cudaStream_t s);
void embed_lookup_rows(const uint8_t* table, uint32_t type, size_t row_stride, int ncols, int lo, int hi,
                       const uint32_t* ids, int rows, float* out, cudaStream_t s);
void store_ring_rows(float* dst, const float* src, int rows, int pos, int cap, int row_floats, cudaStream_t s,
                     const int* pos0p = nullptr);
void drafter_attn_f32_ring(const float* q, const float* kv_k, const float* kv_v, int cap, int rows, int nhead,
                           int nkv, int pos0, const int* pos0p, int window, int nparts, float* part_o, float* part_ml,
                           float* out, cudaStream_t s);
// Tensor-core sliding-window attention for the drafter's block (rows <= 8, 32 heads over 8 kv heads); same
// partial layout and merge as the scalar kernel.
void drafter_attn_tc_swa(const float* q, const float* kv_k, const float* kv_v, int cap, int rows, int nhead,
                         int nkv, int pos0, const int* pos0p, int window, int nparts, float* part_o, float* part_ml,
                         float* out, cudaStream_t s);
void attn_softmax_noncausal(float* scores, int group, int rows, int nkeys, int key_start, int pos0, int window,
                            cudaStream_t s);

// drafter helpers
void dyn_conv2_pre(const float* x, const float* dyn, int ld_dyn, const float* base, float* out, int T, int H,
                   int group, cudaStream_t s);
void dyn_conv2_pre_quant_q8_1(const float* x, const float* dyn, int ld_dyn, const float* base, float* out, void* q8,
                              int T, int H, int group, cudaStream_t s);
void dyn_conv2_add_post(float* x, const float* tmp, const float* dyn, int ld_dyn, const float* base_post, int T, int H,
                        int group, cudaStream_t s, const float* tmp2 = nullptr);
void pack_q_heads(const float* q, float* dst, int rows, int nhead, int group, int kh, int hd, cudaStream_t s);
void unpack_q_heads(const float* src, float* q, int rows, int nhead, int group, int kh, int hd, cudaStream_t s);
void gather_ring(const float* ring, int cap, int start, int n, int row_floats, float* dst, cudaStream_t s);
struct TopkScratch {
    float part_max[16 * 24];
    float warp_max[16 * 192];
    float part_sum[16 * 24];
    int cand_cnt[16];
    int cand_ids[16 * 256];
    float cand_vals[16 * 256];
};
void logits_topk_logprobs(const float* logits, int rows, int vocab, int topk, int* out_ids, float* out_vals,
                          float* out_logz, cudaStream_t s, TopkScratch* scratch = nullptr);

}  // namespace gl
