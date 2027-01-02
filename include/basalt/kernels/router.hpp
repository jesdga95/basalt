// include/basalt/kernels/router.hpp - the MoE router: scores from a gate matrix, the top-k of the biased scores, the chosen
// unbiased scores normalised.
//
// All activations are fp32 and device pointers; a call takes T tokens (any T >= 1) and the result for a token does not depend
// on T or on the token's place in the window. `stream` may be null (the call then synchronises).
#pragma once

#include "basalt/kernels/route_lossy.hpp"

#include <cstdint>

namespace basalt::kernels {

/// Softmax: the top-k of the logits (plus bias) are chosen, their weights the softmax over the chosen logits (the same as
/// the full softmax's top-k renormalised), times weight_scale.
enum class RouterGate : int { SqrtSoftplus = 0, Sigmoid = 1, Softmax = 2 };

struct RouterArgs {
    int n_expert = 384;               ///< at most 512 (128 and 256 take the warp-register select, any other count the generic one)
    int n_embd = 5120;                ///< multiple of 128
    int k = 6;                        ///< at most 16
    float weight_scale = 1.5f;        ///< multiplies the normalised weights
    RouterGate gate = RouterGate::SqrtSoftplus;
    /// --route-prior (opt-in, changes the output): above 0, an expert `held` holds is chosen on s + bias + `prior`; the
    /// weights stay the unbiased s of the chosen, normalised as above.  0 = the plain router, bit for bit.
    float prior = 0.0f;
    ResidentTabs held;
};

/// logits = gate . x (fp32, gate row-major [n_expert][n_embd]); s = the gate function of the logit; the top-k of s + bias
/// are chosen (the lower index wins a tie); weights are the unbiased s of those experts, divided by their sum plus
/// 1e-20, times weight_scale (Softmax: above). `bias` may be null (no bias). `logits` is a [T][n_expert] output (workspace); ids and weights are [T][k].
void router_logits(const float* x, const float* gate, int n_tokens, const RouterArgs& a, float* logits, void* stream);
void router(const float* x, const float* gate, const float* bias, int n_tokens, const RouterArgs& a, float* logits,
            int32_t* ids, float* weights, void* stream);

/// Same as `router_logits` / `router` with BF16 gate weights (exact bit-for-bit match to fp32 weights whose low 16 bits
/// are zero, at half the VRAM and half the memory traffic).
void router_logits_bf16(const float* x, const uint16_t* gate, int n_tokens, const RouterArgs& a, float* logits, void* stream);
/// Target gate: one to four 3072-wide rows by 512 BF16 experts (router_logits_bf16's bits). The gate is read-only and
/// independent of all preceding work: it is staged before the launch dependency.
void router_logits_3072(const float* x, const uint16_t* gate, int rows, float* logits, void* stream);
/// router_logits_bf16 with the launch chosen: `blocks` 0 the plain call's pick; -1 the row-at-a-time kernel; above 0 the
/// register-cached kernel (n_embd 3072 or 5120) with that many blocks along the experts. Every choice gives the same bits; a
/// test and a microbench pick among them.
void router_logits_bf16_blocks(const float* x, const uint16_t* gate, int n_tokens, const RouterArgs& a, float* logits, int blocks,
                               void* stream);
void router_bf16(const float* x, const uint16_t* gate, const float* bias, int n_tokens, const RouterArgs& a, float* logits,
                 int32_t* ids, float* weights, void* stream);

/// 512 sigmoid experts, top-10 (router_select's ids and weights from the same logits), and in the same launch the latent
/// projection y[nt][768] = x[nt][3072] . w[768][3072]^T (bf16_gemv_fp32_mmvf's bits). nt must satisfy
/// router_select_latent_rows; x 8-byte and w 4-byte aligned.
void router_select_latent(const float* logits, const float* bias, int nt, float scale, int32_t* ids, float* weights,
                          const float* x, const uint16_t* w, float* y, void* stream);
/// The token counts router_select_latent takes: 1-4, 6, 8, 12, 16, 32.
bool router_select_latent_rows(int rows);

/// router's choice from logits computed another way (a prompt chunk's scores as one product): the same selection and
/// weights `router` makes from the same logits.
void router_select(const float* logits, const float* bias, int n_tokens, const RouterArgs& a, int32_t* ids, float* weights,
                   void* stream);

/// Standardized dispersion/margin gate thresholds for speculative 1-layer-ahead router selection:
///   (b_hi - b_lo) >= kRouterAheadSpanSigma * sigma
///   (b_r  - b_lo) * k >= sum(b_j - b_lo)  AND  (b_r - b_lo) >= kRouterAheadMarginSigma * sigma
inline constexpr float kRouterAheadSpanSigma = 1.25f;
inline constexpr float kRouterAheadMarginSigma = 0.60f;

/// Speculative 1-layer-ahead selection from precomputed `logits_ahead` [T][a.n_expert] + `bias_next`
/// (without `--route-prior`), using full top-`a.k` statistics and the standardized dispersion/margin gate,
/// writing `ahead_ids` [T][k_ahead] (`-1` for gated-out ranks). Matches the lookahead half of
/// `router_with_lookahead` / `router_bf16_with_lookahead` bit-for-bit.
void router_select_ahead(const float* logits_ahead, const float* bias_next, int n_tokens,
                         const RouterArgs& a, int k_ahead, int32_t* ahead_ids, void* stream);

/// Fused dual-router for layer L and speculative 1-layer-ahead lookahead for layer L+1 from the same input `x`.
/// Layer L's `(logits, ids, weights)` match `router` / `router_bf16` bit-for-bit; `ahead_ids` [T][k_ahead]
/// (1 <= k_ahead <= a.k) holds the top-`k_ahead` experts of `gate_next` + `bias_next` (without `--route-prior`)
/// that pass the standardized dispersion/margin gate, or `-1` otherwise.
void router_with_lookahead(const float* x, const float* gate, const float* bias,
                           const float* gate_next, const float* bias_next,
                           int n_tokens, const RouterArgs& a, int k_ahead,
                           float* logits, float* logits_ahead,
                           int32_t* ids, int32_t* ahead_ids, float* weights, void* stream);
void router_bf16_with_lookahead(const float* x, const uint16_t* gate, const float* bias,
                                const uint16_t* gate_next, const float* bias_next,
                                int n_tokens, const RouterArgs& a, int k_ahead,
                                float* logits, float* logits_ahead,
                                int32_t* ids, int32_t* ahead_ids, float* weights, void* stream);

}  // namespace basalt::kernels
