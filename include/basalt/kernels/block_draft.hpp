// include/basalt/kernels/block_draft.hpp - the two steps a block-diffusion draft pass of the dense stack runs in place of the
// causal window's: the gated delta-net's bidirectional preview, and the routed experts' block-wide coreset.
//
// A draft pass reads one block [anchor, mask, ...] of T rows, every row seeing the whole block, over the conversation's
// committed state, which it never writes: nothing is rolled back after it.
#pragma once

#include "basalt/kernels/gdn_window.hpp"

namespace basalt::kernels {

constexpr int kBlockDraftMaxT = 16;

/// The preview's own weights of one GDN layer (device, fp32), value heads in the window kernels' order.
struct GdnBlockWeights {
    const float* conv_right = nullptr;     // [C][3]: the weight of the row 1, 2 and 3 places to the right
    const float* logit_scale = nullptr;    // [h_v]
    const float* history_bias = nullptr;   // [h_v]
    const float* history_c = nullptr;      // [h_v]
};

/// The preview of rows [0, n_tok), n_tok <= kBlockDraftMaxT, from the inputs dec_gdn_rec takes (state, qkv, conv_w, x, w_alpha, dt, ssm_a, z,
/// gamma, eps, gate_act) into a.y and / or a.y16.  Per value head: q, k, v = SiLU(causal conv + right conv), q and k
/// L2-normalized; each row's output is the softmax over the block's keys (logit_scale q.k) and one history entry
/// (history_bias + history_c log(n_tok / 32)), whose value is the committed state's readout decayed by exp(alpha); then
/// the window's gated RMS norm.  a.h, a.gate, a.beta, a.yq and a.w_beta are not used.
/// With `segs` (device): S sequences' blocks of n_tok rows each, one after the other in every row array, block k on the state
/// segs[k].gdn + state_off; each block's rows are what a launch of it alone gives.
void gdn_block_draft(const DecRecArgs& a, const GdnBlockWeights& w, int n_tok, void* stream, const SegRow* segs = nullptr,
                     size_t state_off = 0, int S = 1);

namespace moe {
/// Keeps the block's expert coreset: each row's n_used largest softmax probabilities summed by expert over the T <= kBlockDraftMaxT rows, the
/// fewest experts (largest first, the lower one on a tie) whose share reaches top_p; every other expert's logit becomes
/// -1e30 in all rows.  logits as top_k's.  S blocks of T rows, one after the other, each with its own coreset.
void block_coreset(float* logits, int ld, int T, int n_expert, int n_used, float top_p, void* stream, int S = 1);
}  // namespace moe

}  // namespace basalt::kernels
