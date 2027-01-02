// src/models/glm5next/forward_scratch.hpp - the forward pass's per-window scratch and the helpers its translation units share.
#pragma once

#include "models/glm5next/forward.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::models::glm5next {

inline bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("glm5next forward: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

/// The per-window scratch, sized for a window of at most `cap` tokens. Every pointer is a device block.
struct GlmForward::Scratch {
    float *streams[2] = {};      // the mHC streams [T][4][E], alternating between the two hc_posts' target
    float *cur = nullptr;        // the sublayer's collapsed streams [T][E]
    float *normed = nullptr;     // ... and its RMS norm
    float *coef_a = nullptr;     // the attention sublayer's mixes [T][24]
    float *coef_f = nullptr;     // the FFN sublayer's mixes [T][24]
    float *hc_ws = nullptr;      // hc_mixes' workspace
    float *hc_head = nullptr;    // [T][4] = 1/4 each: the head's collapse is the unweighted mean of the streams
    float *hsum = nullptr;       // the head's collapsed streams [T][E]

    float *qkv = nullptr;        // [3][T][D] the KDA front's x: one [T][D] slab per stream (q, k, v)
    float *a_mid = nullptr;      // [T][head_dim] and [T][head_dim]: the f and g paths' first projection
    float *z_mid = nullptr;
    float *a = nullptr;          // [T][D] the decay projection
    float *z = nullptr;          // [T][D] the out gate, raw (kda_norm's z)
    float *b_raw = nullptr;      // [T][n_head]
    float *front = nullptr;      // [5][D]: the recurrence's inputs for one token - qn, kn, vout, g, beta
    float *kda_o = nullptr;      // [T][D] the recurrence's read
    float *kda_n = nullptr;      // [T][D] after the gated norm
    float *kda_ext = nullptr;    // [conv-1 + R][3D] a run of R tokens' conv window and q|k|v rows (R = kKdaRows at most)
    float *kda_fr = nullptr;     // [R][4D + 2 n_head] those tokens' fronts

    float *q_lat = nullptr;      // [T][q_lora]
    float *q_norm = nullptr;     // ... after its norm: the query's and the indexer's source
    float *lat_norm = nullptr;   // [T][kv_lora] the compressed latent, normed, as the cache takes it
    float *q = nullptr;          // [T][n_head*qk]
    float *latent_row = nullptr;  // [T][kv_lora] this window's compressed latents
    float *ik = nullptr;         // [T][idx_dim] the indexer's keys
    float *ln_key = nullptr;     // [T][idx_dim] ... after their LayerNorm
    float *ig = nullptr;         // [T][idx_dim] the compressor gates
    float *iq = nullptr;         // [T][idx_heads*idx_dim]
    float *iw = nullptr;         // [T][idx_heads]
    float *q_abs = nullptr;      // [T][n_head][kv_lora] the query with the key projection absorbed
    float *attn_h = nullptr;     // [T][n_head][kv_lora] the sparse attention's per-head output
    float *head_t = nullptr;     // [n_head][T][max(qk,kv_lora)] a window's activations, heads to the front
    float *head_out = nullptr;   // [T][max(kv_lora, v_dim)] one head's product rows, before they join the token's row
    float *tmp = nullptr;        // [T][max(kv_lora, n_head*v_dim)] a second home for a norm or a product
    float *stage_k = nullptr;    // [pools this window completes][kpool][idx_dim], for kpool_compress
    float *stage_g = nullptr;
    float *mla_ws = nullptr;

    float *attn_out = nullptr;   // [T][E]
    float *ffn_out = nullptr;    // [T][E]
    float *mtp_e = nullptr;      // [T][E] the drafter's block: the embedding of the token after each row
    float *mtp_cat = nullptr;    // [T][2E] ... and the row eh_proj reads: that embedding beside the model's hidden
    float *g_d = nullptr;        // the dense MLP's gate, and the shared experts' down projection
    float *u_d = nullptr;
    float *h_d = nullptr;
    float *sh_g = nullptr;       // the shared experts' gate/up/activation [T][shared_ffn()*n_shared]
    float *sh_u = nullptr;
    float *sh_h = nullptr;
    float *rlogits = nullptr;    // [T][n_expert] the router's logits (its workspace)
    float *rweights = nullptr;   // [T][n_used]
    int32_t *rids = nullptr;     // [T][n_used]

    float *scores = nullptr;     // [T][n_pool]
    int32_t *sel_pools = nullptr;  // [T][n_top_pool] the pools the indexer chose
    int32_t *ids = nullptr;      // [T][n_sel] the cells mla_sparse attends
    int32_t *out_n = nullptr;    // [T]
    int32_t *pos_i32 = nullptr;  // [T]
    int32_t *cache_len = nullptr;  // [T]
    int32_t *pool_idxs = nullptr;  // [kpool][n_pool] each pool's member cells
    int32_t *tail_idxs = nullptr;  // [kpool-1][T]
    float *ad_z = nullptr;         // adapter intermediate scratch (when geo_.adapter_rank > 0)
    int32_t *tok_ids = nullptr;    // [T] device token ids for embedding LoRA (when geo_.adapter_rank > 0)
};

/// The mmvq product takes one to eight columns; the q8_1 block holds that many rows plus slack the kernels may read
/// past the last block, so it is a constant of the pass rather than of the window.
constexpr int kMmvqCols = 8;
constexpr size_t kQ8Slack = 1 << 16;

/// fp32 rows this many values or more are what the memo below cannot afford: 16 MiB of floats, where the weights the
/// pass multiplies as rows that it is willing to keep - norms, biases, the router's gate, the mHC mixes - are all
/// under it, and one block's MLA key is two orders over.
constexpr uint64_t kFp32SlotValues = 4ull << 20;

size_t kda_first_floats(const Geometry& g);

}  // namespace basalt::models::glm5next
