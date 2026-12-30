// include/basalt/models/qwen4exp/prefill/kernels.hpp - the element-wise and stateful kernels of a prompt chunk.
//
// T tokens at a time, all row-major with the token as the slow index.  The arithmetic mirrors the per-token native
// kernels (the decode path), batched; where a step is a recurrence in time (the GDN conv and state, the PLE conv)
// the kernel walks the chunk's tokens in order inside one launch.
#pragma once

#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"
#include "basalt/prefill/i8_gemm.hpp"

#include <cstdint>

namespace basalt::prefill {

// ---- hyper-connection (n_embd 2560, hc 4, hc_lr 320)
/// xn[t, c*2560 + d] = R[t,c,d] * rsqrt(mean_d R[t,c,:]^2 + eps) * w_norm[c*2560 + d]; also its BF16 image.
/// `xn16_lo` (null: none) takes bf16(x - xn16): W.xn16 + W.xn16_lo is the product with ~16 mantissa bits of x.
void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo = nullptr);
/// F-1: gr_norm without its FP32 output: the row scales rs[t*4 + c] and the BF16 image; gr_mix_r then reads R.
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo = nullptr);
/// gr_mix with xn recomputed from R, rs and w_norm exactly as gr_norm computes it (the same bits); `mixed` may be null.
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h = nullptr, uint16_t* mixed16_lo = nullptr);
/// The up product gated = lo16 [T, 320] . w_up [10240, 320]^T (BF16 in, FP32 accumulate) and gr_mix_r in one kernel:
/// the gate rows stay in registers.  Each gate value is one m16n8k16 chain over k from zero, the chain cuBLAS runs
/// for this product from kUpMixMinT tokens up (it adds k in another order below), so there the outputs are the two
/// steps' bits.  Any output may be null.  false: a pointer is not aligned for the kernel's vector accesses (nothing ran).
constexpr int64_t kUpMixMinT = 33;
bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
               float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h = nullptr,
               uint16_t* mixed16_lo = nullptr);
/// gr_silu, the int8 image of its rows (codes lq [T][LR], scales ls [T]: prefill/i8_gemm.hpp's plane), then the up
/// product against the int8 rows wq [D][LR] (row scales ws) and gr_mix_r in one kernel - the bits of i8 gemm + gr_mix_r
/// without the FP32 gate rows in memory.  Any output may be null.
void gr_up_mix_q(const float* lo, int8_t* lq, float* ls, const int8_t* wq, const float* ws, const uint16_t* R, const float* rs,
                 const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream);
/// The 2048-wide shape's form on the pack's hc_fp8 rows: silu(lo / hc) as E4M3 codes lq [T][LR] (scale ls[t] = amax /
/// 448, from the FP32 values), the up product against the E4M3 rows wq [D][LR] (BF16 row scales ws) on the FP8 tensor
/// cores, and the mix as gr_up_mix_q's.
void gr_up_mix_f8(const float* lo, uint8_t* lq, float* ls, const uint8_t* wq, const uint16_t* ws, const uint16_t* R,
                  const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T,
                  void* stream);
/// The hc read of one half for a token, all streams at once, over the BF16 rows R [T][HC][N]: with bo, first the
/// previous half's write R += bo 2 sigmoid(inj / hc) (rounded to BF16, stored); then the row scales rs [T][HC], the
/// normed rows z = R rs w_norm, this half's injection logits inj [T][HC] = w_inj (BF16 [HC][D]) . z, and z's BF16
/// image xn16 [T][D] and int8 image (codes xq [T][D], scales xs [T]: prefill/i8_gemm.hpp's plane), either null for none.
/// With cb (in place of bo), the write's bo is summed inside the kernel from the MoE half's outputs, the same bits
/// moe_combine16 gives: bo[t, d] = sum over the k picks of w[t, k] Dm[slot[t, k], d] (BF16 rows), plus
/// shared[t, d] sigmoid(sg[t]).
struct HcCombine {
    const uint16_t* Dm = nullptr;
    const int32_t* slot = nullptr;
    const float* w = nullptr;
    const uint16_t* shared = nullptr;   ///< BF16 rows
    const float* sg = nullptr;
    int k = 0;
};
void hc_read(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs,
             uint16_t* xn16, int8_t* xq, float* xs, int64_t T, void* stream, const HcCombine* cb = nullptr);
/// The 2048-wide shape's hc read for its FP8 hc down product: hc_read without xn16, the normed rows' image as E4M3 codes
/// xq [T][D] with one scale xs[t] = amax / 448 (basalt/kernels/fp8_gemm.hpp's activation rows).
void hc_read_f8(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs,
                uint8_t* xq, float* xs, int64_t T, void* stream, const HcCombine* cb = nullptr);
/// The BF16 rows of n values in the first half of their FP32 allocation to FP32 in place (r_widen), and back (r_narrow).
void r_widen(uint16_t* R, int64_t n, void* stream);
void r_narrow(uint16_t* R, int64_t n, void* stream);
/// gr_mix_r and gr_up_mix over BF16 rows (the prompt path's R; the FP32 forms serve the drafter's own pass)
void gr_mix_r(const uint16_t* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h = nullptr, uint16_t* mixed16_lo = nullptr);
bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const uint16_t* R, const float* rs, const float* w_norm,
               float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h = nullptr,
               uint16_t* mixed16_lo = nullptr);
/// Loads the prompt path's kernel files now, at startup (each file's first launch loads it, milliseconds of host time
/// that would otherwise stall the first prompt).
void warm_prompt_kernels();
/// y[i] = float(x[i]) for n FP16 values (uint16_t bits).
void h_to_f(const uint16_t* x, float* y, int64_t n, void* stream);
/// lo16[t, k] = bf16(silu(lo[t, k] / hc))
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo = nullptr);
/// mixed[t, d] = mean_c xn[t, c, d] * sigmoid(gated[t, c, d]); FP32, BF16 and FP16 (either image may be null).
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h = nullptr, uint16_t* mixed16_lo = nullptr);
/// R[t, c, d] = bf16(R + bo[t, d] * 2 sigmoid(inj[t, c] / hc)) over the BF16 rows (hc_read's write alone)
void gr_write(uint16_t* R, const uint16_t* bo, const float* inj, int64_t T, void* stream);
/// R[t, c, :] = bf16(e[t, :]) for all four streams (the embedding broadcast).
void gr_broadcast(const float* e, uint16_t* R, int64_t T, void* stream);

// ---- GDN: the shared prompt kernels (basalt/kernels/gdn_prompt.hpp)
using kernels::gdn_gates;
using kernels::gdn_recurrence_bf16;
using kernels::gdn_work_bytes;

// ---- MoE
/// softmax over the n_expert, top-k (ties to the lower id), weights renormalised over the k (the native router); `norm` false:
/// the softmax probabilities as they are.
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, int64_t k, void* stream, bool norm = true);
/// hist[e] += the number of the `n` routed ids equal to e (ids outside [0, n_expert) are skipped).
void route_count(const int32_t* ids, int64_t n, uint32_t* hist, int n_expert, void* stream);
/// Expert blob (the engine pack layout, Q2_0) -> BF16 matrices: gate/up interleaved [1280, 2560], down [2560, 640].
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream);
/// h16[n, r] = fp16(silu(gu[n, 2r]) * gu[n, 2r + 1])   (the interleaved expert gate/up)
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream);
/// fp16(silu(g[n, r]) * u[n, r]) of BF16 rows g and u (saturated) as the rows of an int8 plane (prefill/i8_gemm.hpp; the shared expert or a
/// dense FFN, gate and up separate; `width` 0: the expert width, else a multiple of 4), as i8::quantize of the FP16 rows.
void swiglu_pair_i8(const uint16_t* g, const uint16_t* u, void* plane, int64_t n, void* stream, int64_t width = 0);
/// dst[i] = src[i] for n int32s, as a kernel: either side may be mapped host memory, and the copy never waits
/// behind the copy engine's queue (the prompt path's grouping tables, while the expert stream fills it).
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream);
/// dst[0, n) = src[0, n) in 16-byte loads (both 16-byte aligned; src may be mapped host memory: read over PCIe by
/// the kernel, not queued on a copy engine).
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream);
/// Gather rows: dst16[i, :] = x16[src[i], :] (n rows of `width` BF16).
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream);
/// bo[t, :] = shared[t, :] * sigmoid(sg[t]) + sum_j w[t, j] * D[slot[t, j], :] over the k picks
void moe_combine(const float* D, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg, uint16_t* bo,
                 int64_t T, int64_t k, void* stream);
/// moe_combine with peer-reduced slots in [peer_lo, peer_hi) already weighted-summed into peer_acc[t, :]
void moe_combine_peer(const float* D, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg,
                      uint16_t* bo, int64_t T, int64_t k, const float* peer_acc, int32_t peer_lo, int32_t peer_hi,
                      void* stream);
/// bo[t, :] = routed[t, :] + shared[t, :] * sigmoid(sg[t]): the routed sum the fused down product accumulated
/// moe_combine over BF16 slot rows D16 (k 8 or 10)
void moe_combine16(const uint16_t* D16, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg, uint16_t* bo,
                   int64_t T, int64_t k, void* stream);
/// TP=2, each rank holding half of a row's columns: an int8 plane as one card's (the full row's amax, buf 2n + 4
/// floats, `ex` summing it across the ranks): swiglu_pair_i8's, and the FP16 rows' (the attention epilogue's bits)
void swiglu_pair_i8_tp(const uint16_t* g, const uint16_t* u, void* plane, int64_t n, void* stream, int64_t width,
                       float* buf, int rank, void (*ex)(void*, float*, int64_t, void*), void* user);
void tp_quant_rows_f16(const uint16_t* x16, void* plane, int64_t n, int64_t width, float* buf, int rank,
                       void (*ex)(void*, float*, int64_t, void*), void* user, void* stream);
/// TP=2: one rank's MoE half in FP32, moe_combine's sum in its order (Dm16 non-null: BF16 slot rows) added in place
/// onto the shared expert's FP32 rows in `inout`, left unrounded for the all-reduce
void tp_moe_combine32(const float* Dm, const uint16_t* Dm16, const int32_t* slot, const float* w,
                      const float* sg, float* inout, int64_t T, int64_t k, void* stream);

// ---- QSA helpers
/// In place: x[r, :] = x[r, :] * rsqrt(mean x^2 + eps) * w  over rows of `cols` (row stride `ld`).
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream);
/// NEOX rotary on the first 64 dims of each head: x [T, heads, dim] at positions pos0 + t.  The rope
/// scaling (rope_scaling.hpp) rides in as the process config - none is today's arithmetic exactly.
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const basalt::kernels::RopeScaling& scaling, void* stream);
/// rms_rows then rope over T x heads rows of `dim` values (64 <= dim <= 256), the same bits: row (t, h) read at
/// src + t * s_ld + h * s_hs and written at dst + t * d_ld + h * d_hs (in place when they match; from q_full it is
/// also split_q's copy).
void norm_rope(const float* src, int64_t s_ld, int64_t s_hs, float* dst, int64_t d_ld, int64_t d_hs, const float* w,
               int64_t T, int64_t heads, int64_t dim, float eps, int64_t pos0, const basalt::kernels::RopeScaling& scaling,
               void* stream);
/// The same over BF16 rows (src and dst), the arithmetic in FP32 and the result rounded to BF16.
void norm_rope(const uint16_t* src, int64_t s_ld, int64_t s_hs, uint16_t* dst, int64_t d_ld, int64_t d_hs, const float* w,
               int64_t T, int64_t heads, int64_t dim, float eps, int64_t pos0, const basalt::kernels::RopeScaling& scaling,
               void* stream);
/// q_full [T, nh, 512] (q | gate per head) -> q [T, nh, 256] (nh <= 0: shape's NH)
void split_q(const float* q_full, float* q, int64_t T, void* stream, int64_t nh = 0);
/// attn[t, h, d] *= sigmoid(q_full[t, h, 256 + d]) -> out16 (fp16 bits: the o-projection is quantized; nh <= 0: shape's NH)
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t nh = 0);

/// K and V of T consecutive cells (positions pos0..pos0+T-1; K normed and rotated) into the paged pools: FP16
/// (`k_pool`/`v_pool`) or INT8 codes + FP16 scale per 64 (`k_q`...), the decode append's arithmetic.
/// K, V: [T, n_head_kv, 256].
void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const basalt::kernels::KvHostPools* host = nullptr,
               const basalt::kernels::KvHostPools* stage = nullptr, int n_head_kv = 2);

/// kv_append over BF16 K and V rows.
void kv_append(const uint16_t* K, const uint16_t* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const basalt::kernels::KvHostPools* host = nullptr,
               const basalt::kernels::KvHostPools* stage = nullptr, int n_head_kv = 2);

/// fp32 -> fp16 bits and fp32 -> bf16, n elements (the two activation images of the prompt GEMMs).
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream);
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo = nullptr);
/// A dense STQ-Trellis prompt product's epilogue (i8's modes, on the product's rows): `y` is one chunk's FP32
/// product [M][rows] (row stride rows), `dst` the output's [M][ldy] - Store: the FP32 rows; Add: added to them;
/// StoreBF16: rounded to BF16 rows (nearest even, i8_gemm.hpp's).  Shape-independent (no per-shape copy).
void stq_store_epilogue(const float* y, void* dst, i8::Epilogue epi, int64_t rows, int64_t ldy, int64_t M,
                        void* stream);
/// y = fp32(fp16(x)): what an FP16 store of x would read back (the FP16 indexer-key experiment)
void round_f16(const float* x, float* y, int64_t n, void* stream);
/// Expert blob -> FP16 (Q2_0 values are exact in FP16).
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream);

}  // namespace basalt::prefill
