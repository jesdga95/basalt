// include/basalt/kernels/moe_ffn.hpp - the routed-expert FFN of a dense-stack layer: a softmax router picks `n_used` of
// `n_expert` SwiGLU experts per token, a shared expert (an ordinary FFN the caller runs) is gated by a sigmoid, and the
// layer's output joins the BF16 residual.
//
// An expert is one blob [gate | up | down] of NVFP4 blocks (64 values in 36 bytes: four UE4M3 group scales, then 32 code
// bytes where group s keeps value j in the low nibble of byte 8 s + j and value j + 8 in the high one) and an FP32 tail
// {s_gate, s_up, s_down, 0}; gate and up are [ff][hidden] rows, down [hidden][ff].  Rows are tokens, FP32 unless said.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::moe {

/// The expert tables of one layer: `n_expert` blobs `blob` bytes apart from `base` (device).
struct Experts {
    const uint8_t* base = nullptr;
    size_t blob = 0;
    int n_expert = 0, hidden = 0, ff = 0;
};

/// Where an expert's FP32 tail {s_gate, s_up, s_down, 0} lies in its blob, and the blob's bytes (the tail rounded up to a
/// multiple of 144: MMQ strides experts in whole 36-byte blocks, 16-byte aligned) for these widths (multiples of 64).
size_t tail_offset(int hidden, int ff);
size_t blob_bytes(int hidden, int ff);

/// logits[t][r] = x_t . w_r for the `rows` rows of w (BF16 [rows][hidden]: the router's, then the shared expert's gate), x
/// FP32 [T][hidden]; hidden 2048.  Rows of logits are `ld` floats apart.
void router(const float* x, const uint16_t* w, int T, int hidden, int rows, float* logits, int ld, void* stream);

/// x [rows][cols] rounded to INT8 (q) with a scale per 16 values (s [rows][cols / 16]), each group's values in the order the
/// experts' code nibbles come: v0 v8 v1 v9, then the same pairs up to v7 v15.  cols a multiple of 16.
void quantize(const float* x, int rows, int cols, int8_t* q, float* s, void* stream);

/// For each of T tokens (rows of `logits`, `ld` floats apart; the router's `n_expert` outputs come first): softmax over the
/// `n_expert` logits, the `n_used` largest (the lower expert first on a tie) as
/// idx[t][k] with their probabilities renormalised to sum 1 (the sum clamped to 6.1e-5 below) as wgt[t][k], k in descending
/// order of probability.
void top_k(const float* logits, int ld, int T, int n_expert, int n_used, int32_t* idx, float* wgt, void* stream);

/// The pairs p = t * n_used + k of T tokens' choices idx [T][n_used] grouped by expert, for the grouped products of a prompt
/// chunk: bounds [n_expert + 1] (the first entry of each expert's run), and for entry i its token row tok[i], its pair
/// dst[i] and its expert exp[i].  The entries of an expert are in no fixed order.  T * n_used at most 32768.
void group(const int32_t* idx, int T, int n_used, int n_expert, int32_t* bounds, int32_t* tok, int32_t* dst, int32_t* exp, void* stream);

/// h[p][r] = silu(gate_e r . x_t) * (up_e r . x_t) for the pair p = t * n_used + k, e = idx[p], r < ff.  x_t as quantize()
/// gave it (xq [T][hidden], xs [T][hidden / 16]).
void gate_up(const Experts& e, const int8_t* xq, const float* xs, const int32_t* idx, int T, int n_used, float* h, void* stream);

/// y[p][c] = down_e c . h_p for every pair p (h_p rounded to INT8 as quantize() does).  h [T * n_used][ff], y [T * n_used][hidden].
void down(const Experts& e, const float* h, const int32_t* idx, int T, int n_used, float* y, void* stream);

/// The same h and y with each expert's weights read once for all its pairs (a wide decode window's): the pairs by expert in
/// pair order (group_pairs: bounds [n_expert + 1], pair [T * n_used], and `items` [1 + group_items_max] the work items, up
/// to eight pairs of one expert each), then each item's expert rows against its pairs. A pair's sums are formed exactly as
/// gate_up's and down's (the same operations in the same order), so h and y are bitwise theirs at any T.
int group_items_max(int n_expert, int T, int n_used);
void group_pairs(const int32_t* idx, int T, int n_used, int n_expert, int32_t* bounds, int32_t* pair, int32_t* items, void* stream);
void gate_up_grouped(const Experts& e, const int8_t* xq, const float* xs, const int32_t* bounds, const int32_t* pair,
                     const int32_t* items, int T, int n_used, float* h, void* stream);
void down_grouped(const Experts& e, const float* h, const int32_t* bounds, const int32_t* pair, const int32_t* items, int T,
                  int n_used, float* y, void* stream);

/// A decode window's experts on tensor cores (W4A16, FP32 accumulation; kernels/cuda/expert_tile.cuh), hidden 2048 and width
/// 512: the normed rows as f16 at xt::xh_pos (expert_rows), moe_plan's groups (expert_plan.hpp; blobs: each expert's
/// address), then h [entry][ff] (f16, at xh_pos) and y [pair][hidden] (FP32, the pair p = t * n_used + k). A pair's sums
/// are the same at any pair count, tile shape or company.
struct TilePlan {
    const unsigned long long* ptr = nullptr;
    const int32_t* start = nullptr;
    const int32_t* n_groups = nullptr;
    const int32_t* dst = nullptr;
    const int32_t* tok = nullptr;
    int pairs = 0;
};
void expert_rows(const float* x, int rows, int cols, uint16_t* xh, void* stream);
void gate_up_tile(const Experts& e, const TilePlan& p, const uint16_t* xh, uint16_t* h, void* stream);
void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream);

/// resid[t][c] (BF16) = resid[t][c] + sum_k wgt[t][k] y[t * n_used + k][c] + sigmoid(sgate[t * ld]) shared[t][c], in fp32,
/// rounded once.
void combine(uint16_t* resid, const float* y, const float* wgt, const float* sgate, int ld, const float* shared, int T, int n_used,
             int hidden, void* stream);

/// combine with y as FP16 (rows rounded to FP16 by the prompt path's down product).
void combine_f16(uint16_t* resid, const uint16_t* y, const float* wgt, const float* sgate, int ld, const float* shared, int T,
                 int n_used, int hidden, void* stream);

}  // namespace basalt::kernels::moe
